import React from 'react';
import { Download, Eye, ArrowRight, BookOpen, Layers } from 'lucide-react';

interface WhitepaperShowcaseProps {
  onOpenPaper: () => void;
}

export const WhitepaperShowcase: React.FC<WhitepaperShowcaseProps> = ({ onOpenPaper }) => {
  return (
    <section id="whitepaper" className="relative py-28 px-4 sm:px-6 lg:px-8 border-t border-[#1C1C1C] bg-[#070707]">
      <div className="max-w-7xl mx-auto">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          {/* Left Details (7 cols) */}
          <div className="lg:col-span-7">
            <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-3">
              <span className="w-1.5 h-1.5 rounded-full bg-[#34D399] animate-pulse-slow"></span>
              <span>TECHNICAL WHITEPAPER & RESEARCH FINDINGS</span>
            </div>

            <h2 className="text-3xl sm:text-4xl md:text-5xl font-mono font-medium tracking-tight text-[#F5F5F5] leading-tight">
              ARCHITECTURAL STUDY & EXPERIMENTAL REPORT.
            </h2>

            <p className="mt-5 text-base sm:text-lg text-[#8A8A8A] leading-relaxed">
              Explore the complete technical paper detailing the memory architecture, SIMD vectorization kernels, and preliminary benchmark telemetry behind OpenKL.
            </p>

            <div className="mt-8 space-y-4">
              <div className="p-4 rounded border border-[#222222] bg-[#0D0D0D] font-mono text-xs">
                <div className="text-[#34D399] font-semibold mb-1">
                  TITLE: OpenKL: High-Performance Data Engineering & Scientific Computing Infrastructure
                </div>
                <div className="text-[#AAAAAA]">
                  Author: Aksel Aghajanyan • Aqwel AI Research Group • September 2026
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 font-mono text-xs">
                <div className="p-3 rounded bg-[#0A0A0A] border border-[#1E1E1E]">
                  <span className="text-[#666666] block text-[10px]">FOCUS</span>
                  <span className="text-[#F5F5F5]">Zero-Copy Memory</span>
                </div>
                <div className="p-3 rounded bg-[#0A0A0A] border border-[#1E1E1E]">
                  <span className="text-[#666666] block text-[10px]">EXECUTION</span>
                  <span className="text-[#F5F5F5]">SIMD Kernels</span>
                </div>
                <div className="p-3 rounded bg-[#0A0A0A] border border-[#1E1E1E]">
                  <span className="text-[#666666] block text-[10px]">FORMAT</span>
                  <span className="text-[#34D399]">Technical Report (PDF)</span>
                </div>
              </div>
            </div>

            {/* CTAs */}
            <div className="mt-8 flex flex-wrap items-center gap-4">
              <button
                onClick={onOpenPaper}
                className="inline-flex items-center space-x-2 px-5 py-3 rounded bg-[#F5F5F5] text-[#050505] font-mono text-xs font-semibold hover:bg-white transition cursor-pointer"
              >
                <Eye className="w-4 h-4" />
                <span>Read Whitepaper In Browser</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>

              <a
                href="/openkl-technical-report.pdf"
                download="OpenKL_Technical_Report_Aqwel_AI.pdf"
                className="inline-flex items-center space-x-2 px-5 py-3 rounded bg-[#111111] hover:bg-[#1A1A1A] border border-[#282828] text-[#F5F5F5] font-mono text-xs transition"
              >
                <Download className="w-4 h-4 text-[#34D399]" />
                <span>Download PDF (210 KB)</span>
              </a>
            </div>
          </div>

          {/* Right Visual Paper Card / Teaser (5 cols) */}
          <div className="lg:col-span-5">
            <div 
              onClick={onOpenPaper}
              className="group cursor-pointer relative bg-[#0B0B0B] border border-[#242424] hover:border-[#34D399]/60 rounded-lg p-6 sm:p-8 shadow-2xl transition-all duration-300"
            >
              {/* Paper Top Header */}
              <div className="flex items-center justify-between pb-4 border-b border-[#1E1E1E] mb-6">
                <div className="flex items-center space-x-2">
                  <BookOpen className="w-4 h-4 text-[#34D399]" />
                  <span className="font-mono text-xs text-[#8A8A8A]">AQWEL_AI_WHITEPAPER_2026.PDF</span>
                </div>
                <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-[#161616] text-[#34D399] border border-[#282828]">
                  VERIFIED PREVIEW
                </span>
              </div>

              {/* Research Paper Preview Layout */}
              <div className="space-y-4">
                <div className="font-mono text-[11px] text-[#666666]">
                  Aqwel AI Technical Report Series • Ref #KL-2026-09
                </div>

                <h3 className="font-serif text-lg sm:text-xl text-[#F5F5F5] font-normal leading-snug tracking-tight">
                  OpenKL: An Experimental Infrastructure Foundation for High-Throughput Columnar Computation and Zero-Copy Interoperability
                </h3>

                <div className="font-mono text-xs text-[#34D399]">
                  Aksel Aghajanyan &lt;aksel.aghajanyan@aqwel.ai&gt;
                </div>

                <div className="p-3.5 rounded bg-[#070707] border border-[#1A1A1A] text-xs font-mono text-[#8A8A8A] leading-relaxed">
                  <span className="text-[#F5F5F5] font-semibold block mb-1">ABSTRACT EXCERPT:</span>
                  "We introduce OpenKL, an experimental systems foundation addressing memory-bus bottlenecks in data science runtimes through cache-aligned columnar buffers, SIMD execution DAGs, and zero-copy bindings..."
                </div>

                <div className="pt-2 flex items-center justify-between text-xs font-mono text-[#8A8A8A] group-hover:text-[#F5F5F5] transition">
                  <span className="flex items-center space-x-1.5">
                    <Layers className="w-3.5 h-3.5 text-[#34D399]" />
                    <span>Click to open full document</span>
                  </span>
                  <span className="text-[#34D399]">View Paper →</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
