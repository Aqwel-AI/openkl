import React from 'react';
import { Layers, Terminal, Sparkles, Cpu } from 'lucide-react';

export const VerticalStack: React.FC = () => {
  return (
    <section className="relative py-28 px-4 sm:px-6 lg:px-8 border-t border-[#1C1C1C] bg-[#070707] overflow-hidden">
      <div className="max-w-7xl mx-auto relative z-10">
        {/* "BEYOND THE DATAFRAME" Editorial Statement */}
        <div className="max-w-4xl mb-24">
          <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-4">
            <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
            <span>FOUNDATIONAL PARADIGM</span>
          </div>
          <h2 className="text-3xl sm:text-5xl md:text-6xl font-mono font-medium tracking-tight text-[#F5F5F5] leading-tight">
            BEYOND THE DATAFRAME.
          </h2>
          <p className="mt-6 text-lg sm:text-xl text-[#AAAAAA] leading-relaxed max-w-3xl">
            OpenKL is being built as a lower-level foundation for data-intensive Python workloads — bringing data processing, memory, computation, and acceleration closer together.
          </p>
          <div className="mt-4 p-4 rounded bg-[#0D0D0D] border border-[#222222] font-mono text-xs text-[#8A8A8A] max-w-2xl">
            <span className="text-[#34D399] font-semibold">ENGINEERING PRINCIPLE:</span> OpenKL is not designed to replace high-level ergonomics like Pandas or Polars. It aims to serve as the shared, low-overhead compute & memory substrate that powers subsequent generations of data tooling.
          </div>
        </div>

        {/* Vertical Stack Architecture Section */}
        <div className="pt-12 border-t border-[#1C1C1C]">
          <div className="max-w-3xl mb-12">
            <span className="font-mono text-xs text-[#8A8A8A] tracking-wider uppercase block mb-2">
              ECOSYSTEM POSITIONING
            </span>
            <h3 className="text-2xl sm:text-4xl font-mono font-medium tracking-tight text-[#F5F5F5] leading-snug">
              DATA HAS A STACK.<br />
              <span className="text-[#34D399]">OPENKL IS BEING BUILT BENEATH IT.</span>
            </h3>
            <p className="mt-3 text-sm sm:text-base text-[#8A8A8A]">
              An intended architectural map depicting where OpenKL sits relative to traditional data science frameworks and modern hardware.
            </p>
          </div>

          {/* Elegant Vertical Stack Layout */}
          <div className="max-w-4xl mx-auto space-y-4">
            {/* Level 1: Applications */}
            <div className="bg-[#0C0C0C] border border-[#222222] rounded-lg p-5 sm:p-6 transition hover:border-[#333333]">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center space-x-3">
                  <div className="p-2 rounded bg-[#161616] border border-[#282828]">
                    <Sparkles className="w-4 h-4 text-[#8A8A8A]" />
                  </div>
                  <div>
                    <span className="font-mono text-[10px] text-[#666666] tracking-wider uppercase block">
                      LAYER 04 • USER DOMAIN
                    </span>
                    <h4 className="font-mono text-sm sm:text-base font-semibold text-[#F5F5F5]">
                      APPLICATIONS
                    </h4>
                  </div>
                </div>
                <div className="font-mono text-xs text-[#8A8A8A] sm:text-right">
                  Machine Learning • Enterprise Analytics • Scientific Research • Agent Data Pipelines
                </div>
              </div>
            </div>

            {/* Level 2: Data Science */}
            <div className="bg-[#0C0C0C] border border-[#222222] rounded-lg p-5 sm:p-6 transition hover:border-[#333333]">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center space-x-3">
                  <div className="p-2 rounded bg-[#161616] border border-[#282828]">
                    <Terminal className="w-4 h-4 text-[#8A8A8A]" />
                  </div>
                  <div>
                    <span className="font-mono text-[10px] text-[#666666] tracking-wider uppercase block">
                      LAYER 03 • HIGH-LEVEL ABSTRACTION
                    </span>
                    <h4 className="font-mono text-sm sm:text-base font-semibold text-[#F5F5F5]">
                      DATA SCIENCE & API ECOSYSTEM
                    </h4>
                  </div>
                </div>
                <div className="font-mono text-xs text-[#8A8A8A] sm:text-right">
                  Pandas • NumPy • Polars • PyArrow • SciPy
                </div>
              </div>
            </div>

            {/* Level 3: OPENKL [HIGHLIGHTED FOUNDATION] */}
            <div className="bg-[#0F1411] border-2 border-[#34D399]/60 rounded-lg p-6 sm:p-7 shadow-[0_0_30px_rgba(52,211,153,0.06)] relative overflow-hidden">
              <div className="absolute top-0 right-0 px-3 py-1 bg-[#1A3326] border-b border-l border-[#34D399]/40 font-mono text-[10px] text-[#34D399] tracking-wider uppercase">
                RESEARCH FOUNDATION IN ACTIVE DEVELOPMENT
              </div>

              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mt-2">
                <div className="flex items-center space-x-3.5">
                  <div className="p-2.5 rounded bg-[#15271E] border border-[#34D399]/40">
                    <Layers className="w-5 h-5 text-[#34D399]" />
                  </div>
                  <div>
                    <div className="flex items-center space-x-2">
                      <h4 className="font-mono text-base sm:text-lg font-bold text-white tracking-wide">
                        OPENKL CORE
                      </h4>
                      <span className="w-2 h-2 rounded-full bg-[#34D399] animate-pulse-slow"></span>
                    </div>
                    <span className="font-mono text-xs text-[#34D399]/90 mt-0.5 block">
                      Memory Subsystem • Compute Engine • Structured Vector • Unified Runtime
                    </span>
                  </div>
                </div>

                <div className="font-mono text-xs text-[#A8C7B9] sm:text-right leading-relaxed">
                  Zero-copy memory layouts, arena allocators, SIMD vectorized execution graphs, and unified hardware acceleration dispatch.
                </div>
              </div>
            </div>

            {/* Level 4: Hardware */}
            <div className="bg-[#0C0C0C] border border-[#222222] rounded-lg p-5 sm:p-6 transition hover:border-[#333333]">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center space-x-3">
                  <div className="p-2 rounded bg-[#161616] border border-[#282828]">
                    <Cpu className="w-4 h-4 text-[#8A8A8A]" />
                  </div>
                  <div>
                    <span className="font-mono text-[10px] text-[#666666] tracking-wider uppercase block">
                      LAYER 01 • PHYSICAL SILICON
                    </span>
                    <h4 className="font-mono text-sm sm:text-base font-semibold text-[#F5F5F5]">
                      HARDWARE EXECUTION TARGETS
                    </h4>
                  </div>
                </div>
                <div className="font-mono text-xs text-[#8A8A8A] sm:text-right">
                  Multi-core CPU (AVX-512 / NEON) • GPU Acceleration (CUDA / ROCm / Metal) • High-Bandwidth RAM
                </div>
              </div>
            </div>
          </div>

          <div className="mt-8 text-center">
            <span className="font-mono text-xs text-[#666666]">
              * Architectural specification represents the planned systems hierarchy under active research at Aqwel AI.
            </span>
          </div>
        </div>
      </div>
    </section>
  );
};
