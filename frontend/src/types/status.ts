export type State =
  "Checking" | "Connected" | "Unavailable" | "Unknown" | "Invalid response";
export interface Status {
  api: State;
  mongodb: State;
  ai: State;
}
