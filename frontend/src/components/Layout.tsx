import { NavLink, Outlet } from "react-router-dom";

import { useHealth } from "../api/hooks";
import "./Layout.css";

function Mark() {
  // A crescent: the product mark. Decorative.
  return (
    <svg className="shell__mark" viewBox="0 0 32 32" aria-hidden="true">
      <path d="M21 4.5A12 12 0 1 0 27.5 21 9.5 9.5 0 0 1 21 4.5Z" fill="currentColor" />
    </svg>
  );
}

function ServerStatus() {
  const { data, isError, isPending } = useHealth();
  if (isPending) return <p className="shell__status">Connecting to the API…</p>;
  if (isError || !data) {
    return (
      <p className="shell__status shell__status--down" role="status">
        API unreachable
      </p>
    );
  }
  return (
    <p className="shell__status" role="status">
      <span className="shell__dot" aria-hidden="true" />
      API online · {data.available_methods.length} methods ready
    </p>
  );
}

const links = [
  { to: "/", label: "Enhance", end: true },
  { to: "/benchmarks", label: "Benchmarks", end: false },
  { to: "/history", label: "History", end: false },
];

export function Layout() {
  return (
    <div className="shell">
      <aside className="shell__side">
        <NavLink to="/" className="shell__brand" aria-label="NightVision home">
          <Mark />
          <span>NightVision</span>
        </NavLink>
        <nav aria-label="Main">
          <ul className="shell__nav">
            {links.map((link) => (
              <li key={link.to}>
                <NavLink to={link.to} end={link.end} className={({ isActive }) => (isActive ? "shell__link is-active" : "shell__link")}>
                  {link.label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <ServerStatus />
      </aside>
      <main className="shell__main" id="main">
        <Outlet />
      </main>
    </div>
  );
}
