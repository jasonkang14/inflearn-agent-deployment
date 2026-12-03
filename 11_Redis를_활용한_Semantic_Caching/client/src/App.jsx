import { useEffect, useState } from "react";

// API 서버 — 이 앱(http://localhost:5173)과 포트가 달라서 다른 오리진이다.
// 브라우저는 서버가 CORS로 이 오리진을 허락했을 때만 응답을 넘겨준다.
const API_URL = "http://localhost:8000";

// streaming: 도구 이름 → 기다리는 동안 보여 줄 말
const TOOL_LABELS = { check_faq: "FAQ 확인 중…", get_document_name: "문서 고르는 중…", retriever_tool: "문서 찾는 중…" };

// streaming: POST로 받는 SSE를 이벤트 하나씩 꺼낸다. 브라우저의 EventSource는 GET만 보내서 fetch로 받고 직접 나눈다.
// 이벤트 사이는 빈 줄(\n\n), data는 JSON이다. ": ping"(서버가 15초마다 보내는 주석)처럼 data가 없는 덩어리는 건너뛴다.
async function* readEvents(res) {
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { event, data: JSON.parse(data) };
    }
  }
}

export default function App() {
  const [messages, setMessages] = useState([]);  // { role: "me" | "bot", text, status?, meta?, rate? }
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  // conversation-memory: 이 대화의 id — 서버가 첫 응답에 만들어 주고, 다음 요청마다 그대로 돌려보낸다.
  // sessionStorage = 탭마다 따로, 새로고침해도 남는다. (localStorage는 모든 탭이 같이 써서 창 두 개가 한 사람이 된다)
  const [sessionId, setSessionId] = useState(() => sessionStorage.getItem("session_id"));

  useEffect(() => {
    if (sessionId) sessionStorage.setItem("session_id", sessionId);
    else sessionStorage.removeItem("session_id");
  }, [sessionId]);

  // 열 때(새로고침 포함) 한 번: id가 있으면 서버에 저장된 대화를 받아 말풍선을 다시 그린다
  useEffect(() => {
    if (!sessionId) return;
    fetch(`${API_URL}/sessions/${sessionId}/messages`)
      .then((res) => (res.ok ? res.json() : []))
      .then((list) => setMessages(list.map((m) => ({ role: m.role === "user" ? "me" : "bot", text: m.content }))))
      .catch(() => {});  // 서버가 꺼져 있으면 빈 화면으로 시작한다
  }, []);

  function newChat() {
    setSessionId(null);  // id를 버리면 다음 요청에 서버가 새 대화를 연다 (서버에 따로 알리지 않는다)
    setMessages([]);
  }

  async function onSubmit(e) {
    e.preventDefault();
    const message = input.trim();
    if (!message) return;
    setInput("");
    setBusy(true);
    // streaming: 봇 말풍선을 먼저 만들어 두고, 이벤트가 올 때마다 그 말풍선(마지막)을 고친다
    setMessages((m) => [...m, { role: "me", text: message }, { role: "bot", text: "", status: "생각 중…" }]);
    const updateLast = (patch) => setMessages((m) => [...m.slice(0, -1), { ...m.at(-1), ...patch(m.at(-1)) }]);
    const startedAt = performance.now();  // 사용자가 기다린 시간 — 보내기 직전부터
    const seconds = (t) => `${((t - startedAt) / 1000).toFixed(1)}s`;
    let firstToken = null;
    let finished = false;
    let cached = false;  // redis-cache: 캐시에 있던 답이면 서버가 done에 실어 준다
    const first = messages.length === 0;  // redis-cache: 캐시가 다루는 건 대화의 첫 질문뿐이라서 첫 답에만 👍 👎를 단다
    let sid = sessionId;
    try {
      const res = await fetch(`${API_URL}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, session_id: sessionId }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);  // FastAPI 기본 500은 JSON이 아니다 → 본문보다 상태부터
      for await (const { event, data } of readEvents(res)) {
        if (event === "session") setSessionId((sid = data.session_id));
        else if (event === "tool") updateLast(() => ({ status: TOOL_LABELS[data] ?? `${data} 실행 중…` }));
        else if (event === "token") {
          firstToken ??= performance.now();
          updateLast((last) => ({ text: last.text + data, status: null }));
        } else if (event === "done") {
          finished = true;
          cached = data.cached;
        }
      }
      // 서버가 도중에 실패하면 이미 200을 보낸 뒤라 연결만 닫힌다 → done 없이 끝난 스트림은 실패다
      if (!finished) throw new Error("응답이 중간에 끊겼어요");
      const end = performance.now();
      const timing = firstToken ? `첫 글자 ${seconds(firstToken)} · 끝 ${seconds(end)}` : seconds(end);
      updateLast(() => ({ meta: cached ? `⚡ 캐시 · ${timing}` : timing, rate: first ? sid : null }));
    } catch (err) {
      updateLast(() => ({ text: `⚠️ 오류: ${err.message}`, status: null }));  // CORS 차단도 여기로 온다 — "Failed to fetch"
    }
    setBusy(false);
  }

  // redis-cache: 👍면 서버가 이 답을 캐시에 넣고, 캐시에서 나온 답에 👎면 캐시에서 지운다. 질문과 답은 안 보낸다 — 서버가 저장된 대화에서 꺼낸다
  async function rate(i, helpful) {
    const patch = (p) => setMessages((m) => m.map((x, j) => (j === i ? { ...x, ...p(x) } : x)));
    const sid = messages[i].rate;
    patch(() => ({ rate: null }));  // 한 번만 누를 수 있다
    try {
      const res = await fetch(`${API_URL}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sid, helpful }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const { cache } = await res.json();
      const note = { stored: "캐시에 저장", removed: "캐시에서 지움", unchanged: helpful ? "👍" : "👎" }[cache];
      patch((x) => ({ meta: `${x.meta} · ${note}` }));
    } catch {
      patch(() => ({ rate: sid }));  // 못 보냈으면 다시 누를 수 있게
    }
  }

  return (
    <>
      <header>
        <h1>사내 문서 Q&A</h1>
        <small>{sessionId ? `세션 ${sessionId.slice(0, 8)}` : "새 세션"}</small>
        <button type="button" className="new-chat" onClick={newChat} disabled={busy}>새 대화</button>
      </header>
      <main>
        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.role}${m.text ? "" : " wait"}`}>
            {m.text || m.status}
            {m.meta && <div className="meta">{m.meta}</div>}
            {m.rate && (
              <div className="rate">
                <button type="button" onClick={() => rate(i, true)}>👍</button>
                <button type="button" onClick={() => rate(i, false)}>👎</button>
              </div>
            )}
          </div>
        ))}
      </main>
      <form onSubmit={onSubmit}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="예: 연차 휴가는 며칠인가요?" autoFocus />
        <button disabled={busy}>보내기</button>
      </form>
    </>
  );
}
