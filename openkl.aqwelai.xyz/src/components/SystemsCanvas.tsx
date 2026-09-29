import React, { useEffect, useRef } from 'react';

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  alpha: number;
  targetAlpha: number;
  channel: number; // 0: memory, 1: compute, 2: stream
}

interface NodePoint {
  id: string;
  label: string;
  type: string;
  xRatio: number;
  yRatio: number;
  active: boolean;
  pulseTimer: number;
}

export const SystemsCanvas: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animationFrameId: number;
    let width = (canvas.width = canvas.parentElement?.clientWidth || window.innerWidth);
    let height = (canvas.height = canvas.parentElement?.clientHeight || window.innerHeight);

    const handleResize = () => {
      if (!canvas || !canvas.parentElement) return;
      width = canvas.width = canvas.parentElement.clientWidth;
      height = canvas.height = canvas.parentElement.clientHeight;
    };

    window.addEventListener('resize', handleResize);

    // Nodes distributed across viewport
    const nodes: NodePoint[] = [
      { id: 'n1', label: 'CPU::L1_CACHE', type: 'CACHE', xRatio: 0.18, yRatio: 0.28, active: false, pulseTimer: 0 },
      { id: 'n2', label: 'MEM_POOL::ALIGN_64B', type: 'MEMORY', xRatio: 0.32, yRatio: 0.42, active: false, pulseTimer: 10 },
      { id: 'n3', label: 'OPENKL::EXEC_GRAPH', type: 'COMPUTE', xRatio: 0.50, yRatio: 0.32, active: true, pulseTimer: 0 },
      { id: 'n4', label: 'VECTOR::SIMD_AVX512', type: 'VECTOR', xRatio: 0.68, yRatio: 0.45, active: false, pulseTimer: 25 },
      { id: 'n5', label: 'DMA::STREAM_RING', type: 'STREAM', xRatio: 0.82, yRatio: 0.30, active: false, pulseTimer: 40 },
      { id: 'n6', label: 'ZERO_COPY::BUFFER', type: 'BUFFER', xRatio: 0.24, yRatio: 0.68, active: false, pulseTimer: 55 },
      { id: 'n7', label: 'GPU::TENSOR_DISPATCH', type: 'GPU', xRatio: 0.76, yRatio: 0.70, active: false, pulseTimer: 70 },
      { id: 'n8', label: 'CORE::MEM_ARENA', type: 'MEMORY', xRatio: 0.48, yRatio: 0.75, active: false, pulseTimer: 85 },
    ];

    // Particles
    const particleCount = Math.min(Math.floor(width / 22), 55);
    const particles: Particle[] = Array.from({ length: particleCount }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.45,
      vy: (Math.random() - 0.5) * 0.45,
      size: Math.random() > 0.8 ? 2 : 1.2,
      alpha: Math.random() * 0.5 + 0.1,
      targetAlpha: Math.random() * 0.5 + 0.1,
      channel: Math.floor(Math.random() * 3),
    }));

    let mouseX = -1000;
    let mouseY = -1000;

    const handleMouseMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouseX = e.clientX - rect.left;
      mouseY = e.clientY - rect.top;
    };

    const handleMouseLeave = () => {
      mouseX = -1000;
      mouseY = -1000;
    };

    window.addEventListener('mousemove', handleMouseMove);
    document.addEventListener('mouseleave', handleMouseLeave);

    let frame = 0;

    const render = () => {
      frame++;
      ctx.clearRect(0, 0, width, height);

      // 1. Subtle Background Coordinate Grid
      const gridSize = 64;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.022)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 0; x < width; x += gridSize) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      for (let y = 0; y < height; y += gridSize) {
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
      }
      ctx.stroke();

      // 2. Render Node Interconnections
      ctx.lineWidth = 0.8;
      for (let i = 0; i < nodes.length; i++) {
        const nA = nodes[i];
        const ax = nA.xRatio * width;
        const ay = nA.yRatio * height;

        for (let j = i + 1; j < nodes.length; j++) {
          const nB = nodes[j];
          const bx = nB.xRatio * width;
          const by = nB.yRatio * height;
          const dist = Math.hypot(bx - ax, by - ay);

          if (dist < width * 0.38) {
            const connIntensity = 1 - dist / (width * 0.38);
            const isHighlighted = (nA.active || nB.active) && Math.sin(frame * 0.03 + i) > 0.3;
            
            ctx.strokeStyle = isHighlighted
              ? `rgba(52, 211, 153, ${connIntensity * 0.22})`
              : `rgba(255, 255, 255, ${connIntensity * 0.05})`;
            
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
            ctx.stroke();
          }
        }
      }

      // 3. Update & Render Particles
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.x += p.vx;
        p.y += p.vy;

        if (p.x < 0) p.x = width;
        if (p.x > width) p.x = 0;
        if (p.y < 0) p.y = height;
        if (p.y > height) p.y = 0;

        // Mouse proximity interaction
        const mDist = Math.hypot(p.x - mouseX, p.y - mouseY);
        if (mDist < 120) {
          const force = (1 - mDist / 120) * 0.4;
          p.x += (p.x - mouseX) * force * 0.05;
          p.y += (p.y - mouseY) * force * 0.05;
        }

        // Draw particle
        const isGreen = p.channel === 0 && i % 4 === 0;
        ctx.fillStyle = isGreen
          ? `rgba(52, 211, 153, ${p.alpha * 0.9})`
          : `rgba(245, 245, 245, ${p.alpha * 0.6})`;

        ctx.fillRect(p.x - p.size / 2, p.y - p.size / 2, p.size, p.size);

        // Micro-traces for faster particles
        if (isGreen) {
          ctx.strokeStyle = `rgba(52, 211, 153, 0.15)`;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(p.x - p.vx * 12, p.y - p.vy * 12);
          ctx.stroke();
        }
      }

      // 4. Render Architectural System Nodes
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const nx = n.xRatio * width;
        const ny = n.yRatio * height;

        // Periodic node activation
        n.pulseTimer = (n.pulseTimer + 0.3) % 100;
        const isPulsing = n.pulseTimer < 18;

        // Proximity to mouse
        const mouseDist = Math.hypot(nx - mouseX, ny - mouseY);
        const isHovered = mouseDist < 80;

        // Draw Node Box / Reticle
        ctx.strokeStyle = isHovered || isPulsing
          ? 'rgba(52, 211, 153, 0.7)'
          : 'rgba(255, 255, 255, 0.14)';
        ctx.lineWidth = 1;
        
        const boxSize = 7;
        ctx.strokeRect(nx - boxSize / 2, ny - boxSize / 2, boxSize, boxSize);

        // Core center indicator
        ctx.fillStyle = isHovered || isPulsing ? '#34D399' : '#8A8A8A';
        ctx.fillRect(nx - 1.5, ny - 1.5, 3, 3);

        // Draw micro crosshairs on active
        if (isHovered || isPulsing) {
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.35)';
          ctx.beginPath();
          ctx.moveTo(nx - 12, ny);
          ctx.lineTo(nx + 12, ny);
          ctx.moveTo(nx, ny - 12);
          ctx.lineTo(nx, ny + 12);
          ctx.stroke();
        }

        // Draw Technical Label
        ctx.font = '9px "Geist Mono", monospace';
        ctx.fillStyle = isHovered || isPulsing ? '#34D399' : 'rgba(138, 138, 138, 0.7)';
        ctx.fillText(n.label, nx + 10, ny + 3);

        ctx.font = '8px "Geist Mono", monospace';
        ctx.fillStyle = 'rgba(255, 255, 255, 0.25)';
        ctx.fillText(`[${n.type}]`, nx + 10, ny + 13);
      }

      animationFrameId = requestAnimationFrame(render);
    };

    render();

    return () => {
      cancelAnimationFrame(animationFrameId);
      window.removeEventListener('resize', handleResize);
      window.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseleave', handleMouseLeave);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="absolute inset-0 pointer-events-none z-0 opacity-80"
      style={{ filter: 'contrast(1.05)' }}
    />
  );
};
