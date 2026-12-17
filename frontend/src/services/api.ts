import { z } from "zod";
import { baseUrl } from "../config/api";
import type { Status } from "../types/status";
const schema = z.object({
  ready: z.boolean(),
  mongodb: z.boolean(),
  ai: z.boolean(),
});
export async function getStatus(signal: AbortSignal): Promise<Status> {
  const unknown = { mongodb: "Unknown", ai: "Unknown" } as const;
  try {
    const response = await fetch(baseUrl + "/ready", {
      signal: AbortSignal.any([signal, AbortSignal.timeout(6500)]),
    });
    if (![200, 503].includes(response.status))
      return { ...unknown, api: "Unavailable" };
    const data = schema.safeParse(await response.json().catch(() => null)).data;
    if (
      !data ||
      data.ready !== (data.ai && data.mongodb) ||
      data.ready !== response.ok
    )
      return { ...unknown, api: "Invalid response" };
    return {
      api: "Connected",
      mongodb: data.mongodb ? "Connected" : "Unavailable",
      ai: data.ai ? "Connected" : "Unavailable",
    };
  } catch {
    return { ...unknown, api: "Unavailable" };
  }
}
