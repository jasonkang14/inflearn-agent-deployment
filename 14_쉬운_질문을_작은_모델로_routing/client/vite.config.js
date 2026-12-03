import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true },  // 서버의 CORS 허용 오리진(http://localhost:5173)과 맞춘다
});
