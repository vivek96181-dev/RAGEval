import "dotenv/config";
import { z } from "zod";
const origin = z
  .url({ protocol: /^https?$/ })
  .refine((value) => URL.parse(value)?.origin === value);
export const config = z.object({
  JWT_SECRET: z.string().min(48).optional(),
  SERVICE_KEY: z.string().min(48).optional(),
  HOST: z.string().trim().min(1).default("127.0.0.1"),
  PORT: z.coerce.number().int().min(1).max(65535).default(8100),
  NODE_ENV: z
    .enum(["development", "test", "production"])
    .default("development"),
  COOKIE_SECURE: z.enum(["true", "false"]).optional(),
  TRUST_PROXY: z.coerce.number().int().min(0).max(5).default(0),
  MAX_UPLOAD_BYTES: z.coerce
    .number()
    .int()
    .min(1024)
    .max(104857600)
    .default(26214400),
  AI_REQUEST_TIMEOUT_MS: z.coerce
    .number()
    .int()
    .min(5000)
    .max(600000)
    .default(300000),
  MONGODB_URI: z
    .string()
    .regex(/^mongodb(\+srv)?:\/\/[^/\s]+(\/[^\s]*)?$/)
    .default("mongodb://127.0.0.1:27017/rageval_dev"),
  AI_SERVICE_URL: origin.default("http://127.0.0.1:8101"),
  CORS_ORIGINS: z
    .string()
    .default("http://127.0.0.1:5175")
    .transform((value) => value.split(",").map((item) => item.trim()))
    .pipe(z.array(origin)),
});
export type Settings = z.infer<typeof config>;
