import React from 'react';
import { Activity, ShieldCheck, GitCommit, Clock } from 'lucide-react';

interface SubsystemStatus {
  name: string;
  category: string;
  status: 'IN PROGRESS' | 'EXPERIMENTAL' | 'RESEARCH' | 'EARLY' | 'ACTIVE BENCHMARKING';
  statusColor: string;
  target: string;
  notes: string;
}

const STATUS_ITEMS: SubsystemStatus[] = [
  {
    name: 'CORE RUNTIME',
    category: 'RUNTIME LAYER',
    status: 'IN PROGRESS',
    statusColor: 'text-[#34D399] border-[#34D399]/40 bg-[#12241C]',
    target: 'v0.1-alpha',
    notes: 'Low-overhead execution loop, task scheduler, barrier synchronization.',
  },
  {
    name: 'MEMORY RUNTIME',
    category: 'MEMORY SUBSYSTEM',
    status: 'IN PROGRESS',
    statusColor: 'text-[#34D399] border-[#34D399]/40 bg-[#12241C]',
    target: 'v0.1-alpha',
    notes: '64B aligned arenas, buffer pool recycler, zero-copy pointer semantics.',
  },
  {
    name: 'DATA ENGINE',
    category: 'COLUMNAR ENGINE',
    status: 'EXPERIMENTAL',
    statusColor: 'text-[#F5F5F5] border-[#444444] bg-[#161616]',
    target: 'v0.1-beta',
    notes: 'Vectorized expressions, predicate pushdown, chunked parquet streaming.',
  },
  {
    name: 'GPU ACCELERATION',
    category: 'HARDWARE DISPATCH',
    status: 'RESEARCH',
    statusColor: 'text-[#8A8A8A] border-[#333333] bg-[#111111]',
    target: 'v0.2-research',
    notes: 'Unified memory dispatch, async CUDA/Metal stream abstraction kernels.',
  },
  {
    name: 'PYTHON API BINDINGS',
    category: 'INTEROP LAYER',
    status: 'EXPERIMENTAL',
    statusColor: 'text-[#F5F5F5] border-[#444444] bg-[#161616]',
    target: 'v0.1-alpha',
    notes: 'C-API fast paths, DLPack protocol, zero-copy Arrow/NumPy exports.',
  },
  {
    name: 'TECHNICAL DOCUMENTATION',
    category: 'SPECIFICATION',
    status: 'EARLY',
    statusColor: 'text-[#8A8A8A] border-[#333333] bg-[#111111]',
    target: 'v0.1-draft',
    notes: 'Technical whitepapers, architecture specifications, API references.',
  },
];

export const DevelopmentDashboard: React.FC = () => {
  return (
    <section id="development" className="relative py-28 px-4 sm:px-6 lg:px-8 border-t border-[#1C1C1C] bg-[#070707]">
      <div className="max-w-7xl mx-auto">
        {/* Section Header */}
        <div className="max-w-3xl mb-16">
          <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-3">
            <span className="w-1.5 h-1.5 rounded-full bg-[#34D399] animate-pulse-slow"></span>
            <span>ENGINEERING LAB MONITOR</span>
            <span className="text-[#444]">•</span>
            <span className="text-[#8A8A8A]">SUBSYSTEM MATURITY MATRIX</span>
          </div>
          <h2 className="text-3xl sm:text-4xl md:text-5xl font-mono font-medium tracking-tight text-[#F5F5F5]">
            WE’RE BUILDING THE FOUNDATION.
          </h2>
          <p className="mt-4 text-base sm:text-lg text-[#8A8A8A]">
            Real-time status overview of the OpenKL core subsystems under active development by the Aqwel AI systems research group.
          </p>
        </div>

        {/* Laboratory Dashboard Grid */}
        <div className="bg-[#0A0A0A] border border-[#222222] rounded-lg overflow-hidden">
          {/* Dashboard Header Bar */}
          <div className="px-6 py-4 border-b border-[#1C1C1C] bg-[#0E0E0E] flex flex-wrap items-center justify-between gap-4 font-mono text-xs">
            <div className="flex items-center space-x-3 text-[#8A8A8A]">
              <Activity className="w-4 h-4 text-[#34D399]" />
              <span className="text-[#F5F5F5] font-semibold">LAB STATUS: ACTIVE DEVELOPMENT</span>
              <span className="text-[#444] hidden sm:inline">|</span>
              <span className="hidden sm:inline">AQWEL AI SYSTEMS RESEARCH LAB</span>
            </div>
            <div className="flex items-center space-x-4 text-[11px] text-[#666666]">
              <span className="flex items-center space-x-1">
                <Clock className="w-3 h-3 text-[#8A8A8A]" />
                <span>CYCLE: Q3/Q4 2026</span>
              </span>
              <span className="flex items-center space-x-1">
                <GitCommit className="w-3 h-3 text-[#34D399]" />
                <span>BRANCH: dev-core</span>
              </span>
            </div>
          </div>

          {/* Subsystems Table / Matrix */}
          <div className="divide-y divide-[#1A1A1A]">
            {STATUS_ITEMS.map((item, idx) => (
              <div
                key={idx}
                className="px-6 py-5 flex flex-col md:flex-row md:items-center justify-between gap-4 hover:bg-[#0E0E0E] transition"
              >
                {/* Left: Name and Category */}
                <div className="flex items-start sm:items-center space-x-4 min-w-[240px]">
                  <div className="w-2 h-2 rounded-full bg-[#34D399] mt-1.5 sm:mt-0 shrink-0"></div>
                  <div>
                    <h3 className="font-mono text-sm font-semibold text-[#F5F5F5] tracking-wide">
                      {item.name}
                    </h3>
                    <span className="font-mono text-[10px] text-[#666666] tracking-wider uppercase">
                      {item.category}
                    </span>
                  </div>
                </div>

                {/* Center: Notes */}
                <div className="flex-1 md:px-6">
                  <p className="text-xs text-[#8A8A8A] font-mono leading-relaxed">
                    {item.notes}
                  </p>
                </div>

                {/* Right: Target & Status Badge */}
                <div className="flex items-center space-x-3 shrink-0 justify-between md:justify-end">
                  <span className="font-mono text-[10px] text-[#555555] hidden lg:inline">
                    TARGET: {item.target}
                  </span>
                  <span
                    className={`font-mono text-xs px-2.5 py-1 rounded border tracking-wider font-medium ${item.statusColor}`}
                  >
                    {item.status}
                  </span>
                </div>
              </div>
            ))}
          </div>

          {/* Dashboard Footer Note */}
          <div className="px-6 py-3.5 bg-[#080808] border-t border-[#1C1C1C] flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#666666]">
            <div className="flex items-center space-x-2">
              <ShieldCheck className="w-3.5 h-3.5 text-[#34D399]" />
              <span>Private builds and evaluation benchmarks are subject to ongoing architectural iteration.</span>
            </div>
            <span>CONFIDENTIAL RESEARCH SPECIFICATION</span>
          </div>
        </div>
      </div>
    </section>
  );
};
