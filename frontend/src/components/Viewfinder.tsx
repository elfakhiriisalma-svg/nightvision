/**
 * Decorative hero for the empty state: a drawn night scene, dark on one side and lit on the other,
 * with a divider that sweeps once on load. It is an illustration, not a result (aria-hidden).
 */
function Scene() {
  return (
    <svg className="vf__scene" viewBox="0 0 800 460" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id="vf-sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#0b2f3d" />
          <stop offset="0.65" stopColor="#2a7f8c" />
          <stop offset="1" stopColor="#7fc0c4" />
        </linearGradient>
        <radialGradient id="vf-glow" cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" stopColor="#ffd9a0" stopOpacity="0.95" />
          <stop offset="0.35" stopColor="#ffb454" stopOpacity="0.45" />
          <stop offset="1" stopColor="#ffb454" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="vf-snow" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#a9d6d8" />
          <stop offset="1" stopColor="#3f7f8c" />
        </linearGradient>
        <linearGradient id="vf-road" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1d3a4a" />
          <stop offset="1" stopColor="#0d1f2c" />
        </linearGradient>
      </defs>
      <rect width="800" height="460" fill="url(#vf-sky)" />
      <path d="M0 250 L60 205 L95 232 L150 190 L210 238 L260 215 L300 250 L0 250Z" fill="#0a2230" />
      <path d="M470 250 L520 200 L560 228 L620 178 L690 232 L740 205 L800 240 L800 250Z" fill="#0a2230" />
      <g fill="#0b2431">
        {[40, 90, 135, 560, 610, 665, 720, 770].map((x, i) => (
          <path key={x} d={`M${x} 262 L${x + 16} ${196 - (i % 3) * 14} L${x + 32} 262Z`} />
        ))}
      </g>
      <path d="M0 250 H800 V460 H0Z" fill="url(#vf-snow)" />
      <path d="M300 250 L500 250 L690 460 L110 460Z" fill="url(#vf-road)" />
      <path d="M385 250 L415 250 L440 460 L360 460Z" fill="#ffb454" opacity="0.28" />
      <path d="M398 262 H402 V460 H398Z" fill="#ffd9a0" opacity="0.55" />
      <rect x="398" y="118" width="5" height="136" fill="#08151e" />
      <rect x="388" y="112" width="26" height="9" rx="3" fill="#08151e" />
      <circle cx="401" cy="122" r="86" fill="url(#vf-glow)" />
      <circle cx="401" cy="121" r="6" fill="#fff3da" />
      {[150, 210, 275, 520, 585, 650].map((x, i) => (
        <g key={x}>
          <circle cx={x} cy={244 - (i % 3) * 3} r="14" fill="url(#vf-glow)" opacity="0.7" />
          <circle cx={x} cy={244 - (i % 3) * 3} r="2.2" fill="#ffe7bd" />
        </g>
      ))}
    </svg>
  );
}

export function Viewfinder() {
  return (
    <div className="vf" aria-hidden="true">
      <div className="vf__frame">
        <Scene />
        <div className="vf__dark">
          <Scene />
        </div>
        <div className="vf__divider" />
        <span className="vf__tag vf__tag--before">Before</span>
        <span className="vf__tag vf__tag--after">After</span>
        <i className="vf__corner vf__corner--tl" />
        <i className="vf__corner vf__corner--tr" />
        <i className="vf__corner vf__corner--bl" />
        <i className="vf__corner vf__corner--br" />
      </div>
    </div>
  );
}
