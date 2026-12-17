import { randomBytes } from "node:crypto";
import { writeFileSync, existsSync } from "node:fs";
const key = () => randomBytes(48).toString("hex");
const service = key();
if (["backend", "ai-service"].some((dir) => existsSync(dir + "/.env")))
  throw Error(
    "Existing .env detected. Configure both files manually as described in README.",
  );
writeFileSync(
  "backend/.env",
  "JWT_SECRET=" + key() + "\nSERVICE_KEY=" + service + "\n",
  { flag: "wx", mode: 0o600 },
);
writeFileSync("ai-service/.env", "SERVICE_KEY=" + service + "\n", {
  flag: "wx",
  mode: 0o600,
});
