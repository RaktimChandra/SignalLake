import type { ReactNode } from "react";
import type { Dataset } from "../api/types";
import { num, pct } from "../lib/format";

/**
 * The frame: identity, navigation, and a status strip that never lies about
 * where the numbers came from.
 *
 * The strip is the part that earns its space. A console showing a snapshot
 * and a console showing live data look identical, and the difference
 * matters enormously to anyone deciding whether to believe a figure — so it
 * is stated permanently rather than in a toast that disappears.
 */

export interface ViewDef {
  view: string;
  label: string;
  hint: string;
  key: string;
}

interface Props {
  data: Dataset;
  views: ViewDef[];
  current: string;
  onNavigate: (view: string) => void;
  onPalette: () => void;
  theme: string;
  onTheme: () => void;
  apiBase: string;
  onApiBase: (base: string) => void;
  refreshing: boolean;
  children: ReactNode;
}

export function Shell({
  data,
  views,
  current,
  onNavigate,
  onPalette,
  theme,
  onTheme,
  apiBase,
  onApiBase,
  refreshing,
  children,
}: Props) {
  return (
    <div className="shell">
      <header className="masthead">
        <div className="masthead-brand">
          <span className="brandmark" aria-hidden="true">
            <i /> <i /> <i />
          </span>
          <span className="brandname title">SignalLake</span>
          <span className="brandrole eyebrow">resolution console</span>
        </div>

        <nav className="masthead-nav" aria-label="Views">
          {views.map((view) => (
            <button
              key={view.view}
              type="button"
              className="navitem"
              data-active={current === view.view}
              aria-current={current === view.view ? "page" : undefined}
              onClick={() => onNavigate(view.view)}
            >
              {view.label}
              <kbd className="navkey">{view.key}</kbd>
            </button>
          ))}
        </nav>

        <div className="masthead-tools">
          <button type="button" className="toolbtn" onClick={onPalette}>
            Go to <kbd>⌘K</kbd>
          </button>
          <button
            type="button"
            className="toolbtn"
            onClick={onTheme}
            aria-label={`Switch to ${theme === "dark" ? "paper" : "dark"} theme`}
          >
            {theme === "dark" ? "Paper" : "Dark"}
          </button>
        </div>
      </header>

      <div className="statusstrip">
        <span className="status-origin" data-origin={data.origin}>
          <span className="status-dot" aria-hidden="true" />
          {data.origin === "live" ? "live" : "snapshot"}
          {refreshing && <span className="status-busy"> · fetching</span>}
        </span>

        <span className="status-fact">
          <span className="num">{num(data.run.entities)}</span> entities
        </span>
        <span className="status-fact">
          <span className="num">{num(data.run.conformed)}</span> records
        </span>
        <span className="status-fact">
          precision <span className="num">{num(data.benchmark.Precision, 3)}</span>
        </span>
        <span className="status-fact">
          recall <span className="num">{num(data.benchmark.Recall, 3)}</span>
        </span>
        <span className="status-fact">
          servable <span className="num">{pct(data.coverage.servable_share, 0)}</span>
        </span>

        <label className="status-api">
          <span className="sr">API base URL</span>
          <input
            type="url"
            inputMode="url"
            spellCheck={false}
            placeholder="https://api.example — leave empty for the snapshot"
            defaultValue={apiBase}
            onBlur={(event) => onApiBase(event.target.value.trim())}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                onApiBase((event.target as HTMLInputElement).value.trim());
              }
            }}
          />
        </label>
      </div>

      {data.liveError && (
        <p className="banner" role="status">
          Could not reach the API ({data.liveError}), so this is the embedded
          snapshot — real resolved data from the seeded set, built{" "}
          <span className="num">{data.built_at.slice(0, 16).replace("T", " ")}</span>.
        </p>
      )}

      <main className="main">{children}</main>

      <footer className="colophon">
        <span>
          Snapshot built{" "}
          <span className="num">{data.built_at.slice(0, 16).replace("T", " ")}</span>
          {" · "}
          <span className="num">{num(data.run.scored_pairs)}</span> scored pairs
          {" · "}
          resolved in <span className="num">{num(data.run.seconds, 2)}s</span>
        </span>
        <span>
          Every value here names its sources and the policy that chose it.
        </span>
      </footer>
    </div>
  );
}
