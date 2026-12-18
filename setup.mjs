import { randomBytes } from "node:crypto";
import { writeFileSync, existsSync } from "node:fs";

const key = () => randomBytes(48).toString("hex");
const dockerOnly = process.argv.includes("--docker");
const targets = dockerOnly ? [".env"] : [".env", "backend/.env", "ai-service/.env"];

if (targets.some((file) => existsSync(file))) {
  throw Error(
    "Existing .env detected. Configure files manually as described in README.",
  );
}

const jwt = key();
const service = key();
const rootEnv = [
  "FRONTEND_PORT=8180",
  "CORS_ORIGINS=http://127.0.0.1:8180,http://localhost:8180",
  "COOKIE_SECURE=false",
  "OLLAMA_URL=http://host.docker.internal:11434",
  `JWT_SECRET=${jwt}`,
  `SERVICE_KEY=${service}`,
  "",
].join("\n");

writeFileSync(".env", rootEnv, { flag: "wx", mode: 0o600 });
if (!dockerOnly) {
  writeFileSync(
    "backend/.env",
    `JWT_SECRET=${jwt}\nSERVICE_KEY=${service}\n`,
    { flag: "wx", mode: 0o600 },
  );
  writeFileSync("ai-service/.env", `SERVICE_KEY=${service}\n`, {
    flag: "wx",
    mode: 0o600,
  });
}
