import { useEffect, useState } from "react";
import {
  Layers3,
  LayoutDashboard,
  Files,
  MessageSquareText,
  Database,
  FlaskConical,
  Columns3,
  FileBarChart,
  Settings,
  PanelLeft,
  Menu,
  Sun,
  Moon,
  LogOut,
  Plus,
  Folder,
  ArrowRight,
  X,
  Sparkles,
} from "lucide-react";
import { type Account, request } from "./services/core";
import { Dashboard } from "./pages/Dashboard";
import { Workspace } from "./pages/Workspace";
const nav = [
  ["Overview", LayoutDashboard],
  ["Smart Workspace", Sparkles],
  ["Documents", Files],
  ["RAG Playground", MessageSquareText],
  ["Evaluation Datasets", Database],
  ["Experiments", FlaskConical],
  ["Compare", Columns3],
  ["Reports", FileBarChart],
  ["Settings", Settings],
] as const;
const route = () =>
  nav.find(
    ([name]) => location.hash === "#" + name.toLowerCase().replaceAll(" ", "-"),
  )?.[0] ?? "Overview";
function Brand() {
  return (
    <div className="brand">
      <i>
        <Layers3 />
      </i>
      <span>
        RAG<span>Eval</span>
      </span>
    </div>
  );
}
export function App() {
  const [user, setUser] = useState<Account | null>();
  const [page, setPage] = useState(route);
  const [project, setProject] = useState(
    sessionStorage.getItem("project") || "",
  );
  const [light, toggle] = useState(localStorage.theme === "light");
  const [compact, collapse] = useState(false);
  const [open, menu] = useState(false);
  const [register, signup] = useState(false);
  const [err, error] = useState("");
  const [busy, wait] = useState(false);
  const [create, adding] = useState(false);
  const active =
    user?.projects.find((p) => p._id === project) ?? user?.projects[0];
  function choose(id: string) {
    setProject(id);
    sessionStorage.setItem("project", id);
    adding(false);
    menu(false);
    location.hash = "overview";
  }
  async function action(work: () => Promise<void>) {
    wait(true);
    error("");
    try {
      await work();
    } catch (e) {
      error(e instanceof Error ? e.message : "Request failed");
    } finally {
      wait(false);
    }
  }
  useEffect(() => {
    const move = () => {
      window.scrollTo(0, 0);
      setPage(route());
      menu(false);
      error("");
    };
    const expire = () => {
      setUser(null);
      error("Session expired. Sign in again.");
    };
    window.addEventListener("hashchange", move);
    window.addEventListener("expired", expire);
    request<Account>("auth/me")
      .then(setUser)
      .catch((e) => {
        setUser(null);
        if (e.message !== "Sign in required") error(e.message);
      });
    return () => {
      window.removeEventListener("hashchange", move);
      window.removeEventListener("expired", expire);
    };
  }, []);
  useEffect(() => {
    localStorage.theme = light ? "light" : "dark";
    document.documentElement.dataset.theme = localStorage.theme;
  }, [light]);
  const theme = (
    <button
      className="icon"
      aria-label="Toggle theme"
      onClick={() => toggle(!light)}
    >
      {light ? <Moon /> : <Sun />}
    </button>
  );
  const alert = err && <p role="alert">{err}</p>;
  if (user === undefined) return <div className="center">Connecting…</div>;
  if (!user)
    return (
      <main className="center">
        <form
          className="panel login"
          onSubmit={(e) => {
            e.preventDefault();
            const data = Object.fromEntries(new FormData(e.currentTarget));
            void action(async () => {
              await request("auth/" + (register ? "register" : "login"), data);
              setUser(await request("auth/me"));
              signup(false);
            });
          }}
        >
          <div className="row">
            <Brand />
            {theme}
          </div>
          <h1>{register ? "Create account" : "Welcome back"}</h1>
          <p>Evaluate retrieval and answers in a private project.</p>
          <label>
            Email
            <input name="email" autoComplete="email" required type="email" />
          </label>
          <label>
            Password
            <input
              name="password"
              type="password"
              minLength={12}
              maxLength={128}
              placeholder="At least 12 characters"
              autoComplete={register ? "new-password" : "current-password"}
              required
            />
          </label>
          {alert}
          <button className="primary" disabled={busy}>
            {busy ? "Working…" : register ? "Register" : "Sign in"}
            <ArrowRight />
          </button>
          <button
            className="plain"
            type="button"
            onClick={() => {
              error("");
              signup(!register);
            }}
          >
            {register ? "Use existing account" : "Create account"}
          </button>
        </form>
      </main>
    );
  return (
    <div
      className={"shell " + (compact ? "compact " : "") + (open ? "open" : "")}
    >
      {open && (
        <button
          aria-label="Close menu"
          className="shade"
          onClick={() => menu(false)}
        />
      )}
      <aside>
        <Brand />
        <small>Workspace</small>
        <nav>
          {nav.map(([name, Icon], i) => (
            <a
              key={name}
              title={name}
              className={i === 8 ? "settings" : ""}
              aria-current={page === name ? "page" : undefined}
              href={"#" + name.toLowerCase().replaceAll(" ", "-")}
              onClick={() => menu(false)}
            >
              <Icon />
              <span>{name}</span>
            </a>
          ))}
        </nav>
        <Dashboard />
      </aside>
      <div className="stage">
        <header>
          <div className="tools">
            <button
              className="desktop icon"
              aria-label="Collapse sidebar"
              onClick={() => collapse(!compact)}
            >
              <PanelLeft />
            </button>
            <button
              className="mobile icon"
              aria-label="Open menu"
              onClick={() => menu(true)}
            >
              <Menu />
            </button>
            <Folder />
            {active ? (
              <select
                aria-label="Current project"
                value={active._id}
                onChange={(e) => choose(e.target.value)}
              >
                {user.projects.map((p) => (
                  <option key={p._id} value={p._id}>
                    {p.name}
                  </option>
                ))}
              </select>
            ) : (
              "Projects"
            )}
            <button
              className="icon"
              aria-label="New project"
              onClick={() => adding(true)}
            >
              <Plus />
            </button>
          </div>
          <div className="tools">
            {theme}
            <span className="avatar" title={user.email}>
              {user.email[0].toUpperCase()}
            </span>
            <button
              className="icon"
              aria-label="Sign out"
              onClick={() =>
                action(async () => {
                  await request("auth/logout", {});
                  setUser(null);
                  adding(false);
                  choose("");
                })
              }
            >
              <LogOut />
            </button>
          </div>
        </header>
        <main className="content">
          {alert}
          {(!active || create) && (
            <form
              className="panel create"
              onSubmit={(e) => {
                e.preventDefault();
                const name = new FormData(e.currentTarget).get("name");
                void action(async () => {
                  const p = await request<{ _id: string }>("projects", {
                    name,
                  });
                  setUser(await request("auth/me"));
                  choose(p._id);
                });
              }}
            >
              <div className="row">
                <h2>Create a project</h2>
                {active && (
                  <button
                    type="button"
                    aria-label="Cancel"
                    onClick={() => adding(false)}
                  >
                    <X />
                  </button>
                )}
              </div>
              <p>
                Each project keeps its own documents, datasets and experiment
                history.
              </p>
              <label>
                Project name
                <input name="name" maxLength={70} required />
              </label>
              <button disabled={busy} className="primary">
                Create project
              </button>
            </form>
          )}
          {active && (
            <Workspace
              key={active._id}
              project={active}
              page={page}
              email={user.email}
            />
          )}
        </main>
      </div>
    </div>
  );
}
