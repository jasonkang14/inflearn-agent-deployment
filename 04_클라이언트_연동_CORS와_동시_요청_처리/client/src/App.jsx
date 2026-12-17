import { useState } from "react";

// API 서버 — 이 앱(http://localhost:5173)과 포트가 달라서 다른 오리진이다.
// 브라우저는 서버가 CORS로 이 오리진을 허락했을 때만 응답을 넘겨준다.
const API_URL = "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState([]);  // { role: "me" | "bot", text, meta? }
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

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
        body: JSON.stringify({ message }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);  // FastAPI 기본 500은 JSON이 아니다 → 본문보다 상태부터
      const data = await res.json();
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
        <small>v1 — React (react-client)</small>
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
