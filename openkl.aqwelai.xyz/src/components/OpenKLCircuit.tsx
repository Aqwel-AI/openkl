import React from 'react';

interface OpenKLCircuitProps {
  className?: string;
}

export const OpenKLCircuit: React.FC<OpenKLCircuitProps> = ({ className = 'w-full h-auto' }) => {
  // Coordinated mathematical track layout for 'OPENKL' in the OpenAI DevDay circuit style
  const w_total = 1600;
  const h_total = 300;
  const d = 18; // double-line track distance
  const sw = 3.6; // line stroke width
  const r_node = 8.5; // green terminal node radius

  const y_top = 40;
  const y_bot = 275;
  const h = y_bot - y_top;
  const w_let = 195;
  const gap = 44;
  const start_x = (w_total - (6 * w_let + 5 * gap)) / 2;

  const lines: React.ReactNode[] = [];
  const dots: { x: number; y: number; id: string }[] = [];

  const addLine = (x1: number, y1: number, x2: number, y2: number, key: string) => {
    lines.push(
      <line
        key={key}
        x1={x1}
        y1={y1}
        x2={x2}
        y2={y2}
        stroke="#FFFFFF"
        strokeWidth={sw}
        strokeLinecap="round"
      />
    );
  };

  const addPath = (dStr: string, key: string) => {
    lines.push(
      <path
        key={key}
        d={dStr}
        fill="none"
        stroke="#FFFFFF"
        strokeWidth={sw}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    );
  };

  const addDot = (x: number, y: number, id: string) => {
    dots.push({ x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, id });
  };

  const letters = ['O', 'P', 'E', 'N', 'K', 'L'];

  letters.forEach((ch, i) => {
    const x = start_x + i * (w_let + gap);
    const w = w_let;
    const r_c = 48; // outer corner radius

    if (ch === 'O') {
      // Outer stadium / pill
      addLine(x + r_c, y_top, x + w - r_c, y_top, `o-top-${i}`);
      addPath(`M ${x + w - r_c} ${y_top} A ${r_c} ${r_c} 0 0 1 ${x + w} ${y_top + r_c}`, `o-tr-${i}`);
      addLine(x + w, y_top + r_c, x + w, y_bot - r_c, `o-r-${i}`);
      addPath(`M ${x + w} ${y_bot - r_c} A ${r_c} ${r_c} 0 0 1 ${x + w - r_c} ${y_bot}`, `o-br-${i}`);
      addLine(x + w - r_c, y_bot, x + r_c, y_bot, `o-bot-${i}`);
      addPath(`M ${x + r_c} ${y_bot} A ${r_c} ${r_c} 0 0 1 ${x} ${y_bot - r_c}`, `o-bl-${i}`);
      addLine(x, y_bot - r_c, x, y_top + r_c, `o-l-${i}`);
      addPath(`M ${x} ${y_top + r_c} A ${r_c} ${r_c} 0 0 1 ${x + r_c} ${y_top}`, `o-tl-${i}`);

      // Inner stadium
      const r_in = r_c - d;
      addLine(x + d + r_in, y_top + d, x + w - d - r_in, y_top + d, `o-in-top-${i}`);
      addPath(`M ${x + w - d - r_in} ${y_top + d} A ${r_in} ${r_in} 0 0 1 ${x + w - d} ${y_top + d + r_in}`, `o-in-tr-${i}`);
      addLine(x + w - d, y_top + d + r_in, x + w - d, y_bot - d - r_in, `o-in-r-${i}`);
      addPath(`M ${x + w - d} ${y_bot - d - r_in} A ${r_in} ${r_in} 0 0 1 ${x + w - d - r_in} ${y_bot - d}`, `o-in-br-${i}`);
      addLine(x + w - d - r_in, y_bot - d, x + d + r_in, y_bot - d, `o-in-bot-${i}`);
      addPath(`M ${x + d + r_in} ${y_bot - d} A ${r_in} ${r_in} 0 0 1 ${x + d} ${y_bot - d - r_in}`, `o-in-bl-${i}`);
      addLine(x + d, y_bot - d - r_in, x + d, y_top + d + r_in, `o-in-l-${i}`);
      addPath(`M ${x + d} ${y_top + d + r_in} A ${r_in} ${r_in} 0 0 1 ${x + d + r_in} ${y_top + d}`, `o-in-tl-${i}`);

      // Green circuit nodes at transitions
      addDot(x + r_c, y_top, `o-d1-${i}`);
      addDot(x + w - r_c, y_top, `o-d2-${i}`);
      addDot(x + d + r_in, y_top + d, `o-d3-${i}`);
      addDot(x + w - d - r_in, y_top + d, `o-d4-${i}`);

      addDot(x, y_top + r_c, `o-d5-${i}`);
      addDot(x + w, y_top + r_c, `o-d6-${i}`);
      addDot(x + d, y_top + d + r_in, `o-d7-${i}`);
      addDot(x + w - d, y_top + d + r_in, `o-d8-${i}`);

      addDot(x, y_bot - r_c, `o-d9-${i}`);
      addDot(x + w, y_bot - r_c, `o-d10-${i}`);
      addDot(x + d, y_bot - d - r_in, `o-d11-${i}`);
      addDot(x + w - d, y_bot - d - r_in, `o-d12-${i}`);

      addDot(x + r_c, y_bot, `o-d13-${i}`);
      addDot(x + w - r_c, y_bot, `o-d14-${i}`);
      addDot(x + d + r_in, y_bot - d, `o-d15-${i}`);
      addDot(x + w - d - r_in, y_bot - d, `o-d16-${i}`);
    } else if (ch === 'P') {
      // Stem
      addLine(x, y_top, x, y_bot, `p-s1-${i}`);
      addLine(x + d, y_top + d, x + d, y_bot, `p-s2-${i}`);
      addDot(x, y_bot, `p-d1-${i}`);
      addDot(x + d, y_bot, `p-d2-${i}`);
      addDot(x, y_top, `p-d3-${i}`);
      addDot(x + d, y_top + d, `p-d4-${i}`);

      // Top loop
      const y_mid = y_top + h * 0.54;
      const r_lp = (y_mid - y_top) / 2;
      addLine(x, y_top, x + w - r_lp, y_top, `p-lt-${i}`);
      addPath(`M ${x + w - r_lp} ${y_top} A ${r_lp} ${r_lp} 0 0 1 ${x + w - r_lp} ${y_mid}`, `p-la-${i}`);
      addLine(x + w - r_lp, y_mid, x, y_mid, `p-lb-${i}`);

      const r_lp_in = r_lp - d;
      addLine(x + d, y_top + d, x + w - r_lp, y_top + d, `p-lit-${i}`);
      addPath(`M ${x + w - r_lp} ${y_top + d} A ${r_lp_in} ${r_lp_in} 0 0 1 ${x + w - r_lp} ${y_mid - d}`, `p-lia-${i}`);
      addLine(x + w - r_lp, y_mid - d, x + d, y_mid - d, `p-lib-${i}`);

      addDot(x + w - r_lp, y_top, `p-d5-${i}`);
      addDot(x + w - r_lp, y_top + d, `p-d6-${i}`);
      addDot(x + w, y_top + r_lp, `p-d7-${i}`);
      addDot(x + w - d, y_top + r_lp, `p-d8-${i}`);
      addDot(x + w - r_lp, y_mid, `p-d9-${i}`);
      addDot(x + w - r_lp, y_mid - d, `p-d10-${i}`);
      addDot(x, y_mid, `p-d11-${i}`);
      addDot(x + d, y_mid - d, `p-d12-${i}`);
    } else if (ch === 'E') {
      // Stem
      addLine(x, y_top, x, y_bot, `e-s1-${i}`);
      addLine(x + d, y_top + d, x + d, y_bot - d, `e-s2-${i}`);
      addDot(x, y_top, `e-d1-${i}`);
      addDot(x + d, y_top + d, `e-d2-${i}`);
      addDot(x, y_bot, `e-d3-${i}`);
      addDot(x + d, y_bot - d, `e-d4-${i}`);

      // Top bar
      addLine(x, y_top, x + w, y_top, `e-t1-${i}`);
      addLine(x + d, y_top + d, x + w, y_top + d, `e-t2-${i}`);
      addDot(x + w, y_top, `e-d5-${i}`);
      addDot(x + w, y_top + d, `e-d6-${i}`);

      // Mid bar
      const y_m = (y_top + y_bot) / 2;
      addLine(x + d, y_m - d / 2, x + w * 0.78, y_m - d / 2, `e-m1-${i}`);
      addLine(x + d, y_m + d / 2, x + w * 0.78, y_m + d / 2, `e-m2-${i}`);
      addDot(x + d, y_m - d / 2, `e-d7-${i}`);
      addDot(x + d, y_m + d / 2, `e-d8-${i}`);
      addDot(x + w * 0.78, y_m - d / 2, `e-d9-${i}`);
      addDot(x + w * 0.78, y_m + d / 2, `e-d10-${i}`);

      // Bot bar
      addLine(x, y_bot, x + w, y_bot, `e-b1-${i}`);
      addLine(x + d, y_bot - d, x + w, y_bot - d, `e-b2-${i}`);
      addDot(x + w, y_bot, `e-d11-${i}`);
      addDot(x + w, y_bot - d, `e-d12-${i}`);
    } else if (ch === 'N') {
      // Left vertical stem
      addLine(x, y_top, x, y_bot, `n-l1-${i}`);
      addLine(x + d, y_top, x + d, y_bot, `n-l2-${i}`);
      addDot(x, y_top, `n-d1-${i}`);
      addDot(x + d, y_top, `n-d2-${i}`);
      addDot(x, y_bot, `n-d3-${i}`);
      addDot(x + d, y_bot, `n-d4-${i}`);

      // Right vertical stem
      addLine(x + w - d, y_top, x + w - d, y_bot, `n-r1-${i}`);
      addLine(x + w, y_top, x + w, y_bot, `n-r2-${i}`);
      addDot(x + w - d, y_top, `n-d5-${i}`);
      addDot(x + w, y_top, `n-d6-${i}`);
      addDot(x + w - d, y_bot, `n-d7-${i}`);
      addDot(x + w, y_bot, `n-d8-${i}`);

      // Diagonal double tracks
      addLine(x, y_top, x + w - d, y_bot, `n-dg1-${i}`);
      addLine(x + d, y_top, x + w, y_bot, `n-dg2-${i}`);
    } else if (ch === 'K') {
      // Left vertical stem
      addLine(x, y_top, x, y_bot, `k-s1-${i}`);
      addLine(x + d, y_top, x + d, y_bot, `k-s2-${i}`);
      addDot(x, y_top, `k-d1-${i}`);
      addDot(x + d, y_top, `k-d2-${i}`);
      addDot(x, y_bot, `k-d3-${i}`);
      addDot(x + d, y_bot, `k-d4-${i}`);

      const y_m = (y_top + y_bot) / 2;
      // Upper branch
      addLine(x + d, y_m - d / 2, x + w, y_top, `k-u1-${i}`);
      addLine(x + d, y_m + d / 2, x + w - d, y_top, `k-u2-${i}`);
      addDot(x + d, y_m - d / 2, `k-d5-${i}`);
      addDot(x + d, y_m + d / 2, `k-d6-${i}`);
      addDot(x + w, y_top, `k-d7-${i}`);
      addDot(x + w - d, y_top, `k-d8-${i}`);

      // Lower branch
      const branch_x = x + d + 30;
      const branch_y = y_m + 22;
      addLine(branch_x, branch_y, x + w, y_bot, `k-lw1-${i}`);
      addLine(branch_x, branch_y + d, x + w - d, y_bot, `k-lw2-${i}`);
      addDot(branch_x, branch_y, `k-d9-${i}`);
      addDot(branch_x, branch_y + d, `k-d10-${i}`);
      addDot(x + w, y_bot, `k-d11-${i}`);
      addDot(x + w - d, y_bot, `k-d12-${i}`);
    } else if (ch === 'L') {
      // Left vertical stem
      addLine(x, y_top, x, y_bot, `l-s1-${i}`);
      addLine(x + d, y_top, x + d, y_bot - d, `l-s2-${i}`);
      addDot(x, y_top, `l-d1-${i}`);
      addDot(x + d, y_top, `l-d2-${i}`);
      addDot(x, y_bot, `l-d3-${i}`);
      addDot(x + d, y_bot - d, `l-d4-${i}`);

      // Bottom horizontal arm
      addLine(x, y_bot, x + w, y_bot, `l-b1-${i}`);
      addLine(x + d, y_bot - d, x + w, y_bot - d, `l-b2-${i}`);
      addDot(x + w, y_bot, `l-d5-${i}`);
      addDot(x + w, y_bot - d, `l-d6-${i}`);
    }
  });

  return (
    <div className={`relative overflow-hidden select-none pointer-events-none ${className}`}>
      <svg
        viewBox={`0 0 ${w_total} ${h_total}`}
        className="w-full h-full object-contain"
        preserveAspectRatio="xMidYMax meet"
      >
        <defs>
          <filter id="nodeGlow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="3.5" result="glow" />
            <feComposite in="SourceGraphic" in2="glow" operator="over" />
          </filter>
        </defs>

        {/* Parallel Circuit Lines */}
        <g strokeLinecap="round" strokeLinejoin="round">
          {lines}
        </g>

        {/* Vibrant Green Circular Nodes */}
        <g filter="url(#nodeGlow)">
          {dots.map((dItem) => (
            <circle
              key={dItem.id}
              cx={dItem.x}
              cy={dItem.y}
              r={r_node}
              fill="#00D26A"
              className="transition-transform duration-300 hover:scale-125"
            />
          ))}
        </g>
      </svg>
    </div>
  );
};
