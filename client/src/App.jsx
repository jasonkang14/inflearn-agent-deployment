import { useEffect, useState } from "react";

// API 서버 — 이 앱(http://localhost:5173)과 포트가 달라서 다른 오리진이다.
// 브라우저는 서버가 CORS로 이 오리진을 허락했을 때만 응답을 넘겨준다.
const API_URL = "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState([]);  // { role: "me" | "bot", text, meta? }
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
    setMessages((m) => [...m, { role: "me", text: message }]);
    const startedAt = performance.now();  // 사용자가 기다린 시간 — 보내기 직전부터 답을 받을 때까지
    let reply;
    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, session_id: sessionId }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);  // FastAPI 기본 500은 JSON이 아니다 → 본문보다 상태부터
      const data = await res.json();
      setSessionId(data.session_id);
      reply = { role: "bot", text: data.answer, meta: `${((performance.now() - startedAt) / 1000).toFixed(1)}s` };
    } catch (err) {
      reply = { role: "bot", text: `⚠️ 오류: ${err.message}` };  // CORS 차단도 여기로 온다 — "Failed to fetch"
    }
    setMessages((m) => [...m, reply]);
    setBusy(false);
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
          <div key={i} className={`msg ${m.role}`}>
            {m.text}
            {m.meta && <div className="meta">{m.meta}</div>}
          </div>
        ))}
        {busy && <div className="msg bot wait">생각 중…</div>}
      </main>
      <form onSubmit={onSubmit}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="예: 연차 휴가는 며칠인가요?" autoFocus />
        <button disabled={busy}>보내기</button>
      </form>
    </>
  );
}
