import React, { useEffect, useState } from 'react';

export const DevDayTokens: React.FC = () => {
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });

  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      // Normalize mouse coordinates (-1 to 1)
      const x = (e.clientX / window.innerWidth - 0.5) * 2;
      const y = (e.clientY / window.innerHeight - 0.5) * 2;
      setMousePos({ x, y });
    };

    window.addEventListener('mousemove', handleMouseMove);
    return () => window.removeEventListener('mousemove', handleMouseMove);
  }, []);

  return (
    <div className="absolute inset-0 pointer-events-none overflow-hidden z-0 select-none">
      {/* 1. TOP TOKEN: White rounded dome with asterisk eyes (* *) */}
      <div
        className="absolute top-8 sm:top-12 left-1/2 -translate-x-1/2 transition-transform duration-700 ease-out"
        style={{
          transform: `translate(calc(-50% + ${mousePos.x * 12}px), ${mousePos.y * 10}px)`,
        }}
      >
        <div className="w-22 sm:w-28 h-12 sm:h-16 rounded-t-full bg-[#E5E7EB] flex items-center justify-center space-x-3.5 sm:space-x-4 shadow-[0_10px_30px_rgba(255,255,255,0.06)] animate-float-slow">
          <span className="text-black font-mono text-xl sm:text-2xl font-bold mt-1.5">✱</span>
          <span className="text-black font-mono text-xl sm:text-2xl font-bold mt-1.5">✱</span>
        </div>
      </div>

      {/* 2. LEFT FLANK TOKEN: Green circle with dash eye/mouth (-) */}
      <div
        className="absolute top-1/2 translate-y-10 sm:translate-y-14 left-4 sm:left-12 lg:left-20 transition-transform duration-700 ease-out"
        style={{
          transform: `translate(${mousePos.x * -16}px, ${mousePos.y * -14}px)`,
        }}
      >
        <div className="w-24 sm:w-32 h-24 sm:h-32 rounded-full bg-[#00D26A] flex items-center justify-center shadow-[0_0_50px_rgba(0,210,106,0.3)] animate-float-medium">
          <div className="w-7 sm:w-9 h-1.5 sm:h-2 bg-black rounded-full" />
        </div>
      </div>

      {/* 3. RIGHT FLANK TOKEN: Charcoal circle with chevron eyes (^ ^) */}
      <div
        className="absolute top-1/2 translate-y-12 sm:translate-y-16 right-4 sm:right-12 lg:right-20 transition-transform duration-700 ease-out"
        style={{
          transform: `translate(${mousePos.x * 18}px, ${mousePos.y * -12}px)`,
        }}
      >
        <div className="w-22 sm:w-28 h-22 sm:h-28 rounded-full bg-[#27282D] border border-[#3A3B42] flex items-center justify-center space-x-3 sm:space-x-3.5 shadow-2xl animate-float-slow">
          <span className="text-white font-mono text-xl sm:text-2xl font-bold">^</span>
          <span className="text-white font-mono text-xl sm:text-2xl font-bold">^</span>
        </div>
      </div>

      {/* 4. RIGHT EDGE TOKEN: Electric blue peeking dome */}
      <div
        className="hidden md:block absolute right-0 top-1/3 transition-transform duration-700 ease-out"
        style={{
          transform: `translate(${mousePos.x * 8}px, ${mousePos.y * 15}px)`,
        }}
      >
        <div className="w-7 sm:w-9 h-20 sm:h-28 rounded-l-full bg-[#2563EB] shadow-[0_0_30px_rgba(37,99,235,0.4)]" />
      </div>

      {/* 5. BOTTOM EDGE PEEK: Subtle orange circle */}
      <div
        className="hidden sm:block absolute -bottom-10 left-1/3 transition-transform duration-700 ease-out"
        style={{
          transform: `translate(${mousePos.x * -10}px, ${mousePos.y * -8}px)`,
        }}
      >
        <div className="w-18 sm:w-22 h-18 sm:h-22 rounded-full bg-[#F97316] opacity-70 shadow-[0_0_40px_rgba(249,115,22,0.3)]" />
      </div>
    </div>
  );
};
