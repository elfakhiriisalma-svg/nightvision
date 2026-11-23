import { Link } from "react-router-dom";

export function NotFoundPage() {
  return (
    <div className="nv-page">
      <div className="nv-panel nv-empty">
        <h1>Page not found</h1>
        <p>The address you opened does not exist.</p>
        <Link className="nv-button" to="/">
          Back to Enhance
        </Link>
      </div>
    </div>
  );
}
