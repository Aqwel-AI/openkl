import React, { useState } from 'react';
import { Database, Cpu, Layers, Zap, HardDrive, ArrowDown, Sparkles } from 'lucide-react';

interface TierDetail {
  id: string;
  name: string;
  badge: string;
  description: string;
  specs: string[];
}

const TIER_DETAILS: Record<string, TierDetail> = {
  sources: {
    id: 'sources',
    name: 'DATA SOURCES & INGESTION',
    badge: 'STAGE 01',
    description: 'Direct ingestion from Parquet, Arrow IPC, CSV streams, and distributed memory blocks without pre-materialization copies.',
    specs: ['Zero-copy memory mapping (mmap)', 'Streaming chunk deserializer', 'Columnar schema projection on read'],
  },
  engine: {
    id: 'engine',
    name: 'DATA ENGINE & QUERY PLANNER',
    badge: 'STAGE 02',
    description: 'Logical optimization layer parsing dataframe expressions into a vectorized topological execution plan.',
    specs: ['Filter & projection pushdown', 'Predicate vectorization', 'Lazy node DAG compilation'],
  },
  memory: {
    id: 'memory',
    name: 'OPENKL :: MEMORY RUNTIME',
    badge: 'CORE SUBSYSTEM',
    description: 'Custom 64-byte aligned arena allocator designed to prevent heap fragmentation and maximize cache locality.',
    specs: ['64-byte aligned cache lines', 'Zero-copy memory borrowing', 'Pooled buffer reuse & slab allocator'],
  },
  compute: {
    id: 'compute',
    name: 'OPENKL :: COMPUTE GRAPH',
    badge: 'CORE SUBSYSTEM',
    description: 'SIMD-accelerated math kernels operating over contiguous memory blocks with thread-pool work stealing.',
    specs: ['AVX-512 / ARM NEON vectorization', 'Cache-conscious partition joins', 'Multi-threaded worker work stealing'],
  },
  vector: {
    id: 'vector',
    name: 'OPENKL :: STRUCTURED VECTOR',
    badge: 'CORE SUBSYSTEM',
    description: 'High-density bitmasked null representation and typed continuous columns designed for fast vector operations.',
    specs: ['Bitmap null masks (1-bit overhead)', 'Dictionary-encoded string buffers', 'Continuous memory strides'],
  },
  acceleration: {
    id: 'acceleration',
    name: 'ACCELERATION DISPATCH LAYER',
    badge: 'STAGE 04',
    description: 'Experimental hardware-aware abstraction layer routing kernels to multi-core CPU or offloading to GPU execution buffers.',
    specs: ['Unified memory addressing abstractions', 'Dynamic kernel device selector', 'Asynchronous stream execution'],
  },
  hardware: {
    id: 'hardware',
    name: 'HARDWARE EXECUTION TARGETS',
    badge: 'STAGE 05',
    description: 'Physical heterogeneous hardware targets leveraging modern CPU instruction sets and GPU compute pipelines.',
    specs: ['Multi-socket CPU (x86_64 / aarch64)', 'Compute GPU (CUDA / ROCm / Metal)', 'High-bandwidth system RAM'],
  },
};

export const ArchitectureDiagram: React.FC = () => {
  const [activeTier, setActiveTier] = useState<string>('compute');
  const detail = TIER_DETAILS[activeTier] || TIER_DETAILS.compute;

  return (
    <section id="architecture" className="relative py-28 px-4 sm:px-6 lg:px-8 border-t border-[#1C1C1C] bg-[#050505] overflow-hidden">
      {/* Background Grid */}
      <div className="absolute inset-0 tech-grid-pattern opacity-40 pointer-events-none" />

      <div className="max-w-7xl mx-auto relative z-10">
        {/* Section Header */}
        <div className="max-w-3xl mb-16">
          <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-3">
            <span className="w-1.5 h-1.5 rounded-full bg-[#34D399] animate-pulse-slow"></span>
            <span>SYSTEMS ARCHITECTURE PIPELINE</span>
            <span className="text-[#444]">•</span>
            <span className="text-[#8A8A8A]">INTERNAL EXECUTION TOPOLOGY</span>
          </div>
          <h2 className="text-3xl sm:text-4xl md:text-5xl font-mono font-medium tracking-tight text-[#F5F5F5]">
            FROM SOURCE TO SILICON.
          </h2>
          <p className="mt-4 text-base sm:text-lg text-[#8A8A8A] leading-relaxed">
            OpenKL is engineered as a unified execution runtime. Every phase minimizes memory allocations, avoids serialization overhead, and keeps intermediate data in high-speed hardware cache lines.
          </p>
        </div>

        {/* Systems Diagram Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Main Visual Topology Flow (7 Cols) */}
          <div className="lg:col-span-7 bg-[#090909] border border-[#222222] rounded-lg p-6 sm:p-8 relative">
            <div className="flex items-center justify-between pb-5 border-b border-[#1A1A1A] mb-8">
              <span className="font-mono text-xs text-[#8A8A8A] tracking-wider uppercase">
                TOPOLOGY / EXECUTION FLOW
              </span>
              <span className="font-mono text-[11px] text-[#34D399] flex items-center space-x-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
                <span>INTERACTIVE INSPECTOR</span>
              </span>
            </div>

            {/* Stage 1: Data Sources */}
            <div
              onClick={() => setActiveTier('sources')}
              className={`p-4 rounded border transition-all cursor-pointer ${
                activeTier === 'sources'
                  ? 'border-[#34D399] bg-[#121212] shadow-[0_0_20px_rgba(52,211,153,0.08)]'
                  : 'border-[#222222] bg-[#0C0C0C] hover:border-[#383838]'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-3">
                  <Database className="w-4 h-4 text-[#8A8A8A]" />
                  <span className="font-mono text-xs sm:text-sm text-[#F5F5F5] font-medium tracking-wide">
                    DATA SOURCES
                  </span>
                </div>
                <span className="font-mono text-[10px] text-[#8A8A8A] uppercase">
                  Parquet • IPC • Memory Stream
                </span>
              </div>
            </div>

            {/* Connector */}
            <div className="flex justify-center py-2">
              <ArrowDown className="w-4 h-4 text-[#333333]" />
            </div>

            {/* Stage 2: Data Engine */}
            <div
              onClick={() => setActiveTier('engine')}
              className={`p-4 rounded border transition-all cursor-pointer ${
                activeTier === 'engine'
                  ? 'border-[#34D399] bg-[#121212] shadow-[0_0_20px_rgba(52,211,153,0.08)]'
                  : 'border-[#222222] bg-[#0C0C0C] hover:border-[#383838]'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-3">
                  <Layers className="w-4 h-4 text-[#8A8A8A]" />
                  <span className="font-mono text-xs sm:text-sm text-[#F5F5F5] font-medium tracking-wide">
                    DATA ENGINE
                  </span>
                </div>
                <span className="font-mono text-[10px] text-[#8A8A8A] uppercase">
                  Logical Plan • Predicate Pushdown
                </span>
              </div>
            </div>

            {/* Connector */}
            <div className="flex justify-center py-2">
              <ArrowDown className="w-4 h-4 text-[#333333]" />
            </div>

            {/* Stage 3: OpenKL Core (Split into Memory / Compute / Vector) */}
            <div className="border border-[#282828] rounded bg-[#070707] p-4 relative">
              <div className="flex items-center justify-between mb-3 pb-2 border-b border-[#1A1A1A]">
                <div className="flex items-center space-x-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
                  <span className="font-mono text-xs font-semibold text-[#F5F5F5] tracking-wider">
                    OPENKL CORE SUBSYSTEM
                  </span>
                </div>
                <span className="font-mono text-[10px] text-[#34D399] bg-[#12241C] border border-[#245C41] px-1.5 py-0.5 rounded">
                  LOW-LEVEL RUNTIME
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {/* Memory Box */}
                <div
                  onClick={() => setActiveTier('memory')}
                  className={`p-3 rounded border transition-all cursor-pointer ${
                    activeTier === 'memory'
                      ? 'border-[#34D399] bg-[#161616]'
                      : 'border-[#222222] bg-[#0D0D0D] hover:border-[#383838]'
                  }`}
                >
                  <div className="flex items-center space-x-2 mb-1">
                    <HardDrive className="w-3.5 h-3.5 text-[#34D399]" />
                    <span className="font-mono text-xs text-[#F5F5F5] font-semibold">MEMORY</span>
                  </div>
                  <p className="font-mono text-[10px] text-[#8A8A8A]">
                    64B Align • Arenas • Zero-Copy
                  </p>
                </div>

                {/* Compute Box */}
                <div
                  onClick={() => setActiveTier('compute')}
                  className={`p-3 rounded border transition-all cursor-pointer ${
                    activeTier === 'compute'
                      ? 'border-[#34D399] bg-[#161616]'
                      : 'border-[#222222] bg-[#0D0D0D] hover:border-[#383838]'
                  }`}
                >
                  <div className="flex items-center space-x-2 mb-1">
                    <Zap className="w-3.5 h-3.5 text-[#34D399]" />
                    <span className="font-mono text-xs text-[#F5F5F5] font-semibold">COMPUTE</span>
                  </div>
                  <p className="font-mono text-[10px] text-[#8A8A8A]">
                    SIMD Kernels • Work-Steal
                  </p>
                </div>

                {/* Vector Box */}
                <div
                  onClick={() => setActiveTier('vector')}
                  className={`p-3 rounded border transition-all cursor-pointer ${
                    activeTier === 'vector'
                      ? 'border-[#34D399] bg-[#161616]'
                      : 'border-[#222222] bg-[#0D0D0D] hover:border-[#383838]'
                  }`}
                >
                  <div className="flex items-center space-x-2 mb-1">
                    <Sparkles className="w-3.5 h-3.5 text-[#34D399]" />
                    <span className="font-mono text-xs text-[#F5F5F5] font-semibold">VECTOR</span>
                  </div>
                  <p className="font-mono text-[10px] text-[#8A8A8A]">
                    Bitmap Masks • Strides
                  </p>
                </div>
              </div>
            </div>

            {/* Connector */}
            <div className="flex justify-center py-2">
              <ArrowDown className="w-4 h-4 text-[#333333]" />
            </div>

            {/* Stage 4: Acceleration */}
            <div
              onClick={() => setActiveTier('acceleration')}
              className={`p-4 rounded border transition-all cursor-pointer ${
                activeTier === 'acceleration'
                  ? 'border-[#34D399] bg-[#121212] shadow-[0_0_20px_rgba(52,211,153,0.08)]'
                  : 'border-[#222222] bg-[#0C0C0C] hover:border-[#383838]'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-3">
                  <Zap className="w-4 h-4 text-[#8A8A8A]" />
                  <span className="font-mono text-xs sm:text-sm text-[#F5F5F5] font-medium tracking-wide">
                    ACCELERATION DISPATCH
                  </span>
                </div>
                <span className="font-mono text-[10px] text-[#8A8A8A] uppercase">
                  Research • Unified Offload
                </span>
              </div>
            </div>

            {/* Connector */}
            <div className="flex justify-center py-2">
              <ArrowDown className="w-4 h-4 text-[#333333]" />
            </div>

            {/* Stage 5: Hardware */}
            <div
              onClick={() => setActiveTier('hardware')}
              className={`p-4 rounded border transition-all cursor-pointer ${
                activeTier === 'hardware'
                  ? 'border-[#34D399] bg-[#121212] shadow-[0_0_20px_rgba(52,211,153,0.08)]'
                  : 'border-[#222222] bg-[#0C0C0C] hover:border-[#383838]'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-3">
                  <Cpu className="w-4 h-4 text-[#8A8A8A]" />
                  <span className="font-mono text-xs sm:text-sm text-[#F5F5F5] font-medium tracking-wide">
                    CPU • GPU • UNIFIED RAM
                  </span>
                </div>
                <span className="font-mono text-[10px] text-[#34D399] uppercase">
                  Physical Execution
                </span>
              </div>
            </div>
          </div>

          {/* Interactive Inspector Sidebar (5 Cols) */}
          <div className="lg:col-span-5 bg-[#0A0A0A] border border-[#222222] rounded-lg p-6 sm:p-7 relative flex flex-col justify-between min-h-[460px]">
            <div>
              <div className="flex items-center justify-between pb-3 border-b border-[#1C1C1C] mb-5">
                <span className="font-mono text-[11px] text-[#34D399] tracking-wider font-semibold">
                  SUBSYSTEM INSPECTION
                </span>
                <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-[#161616] border border-[#282828] text-[#8A8A8A]">
                  {detail.badge}
                </span>
              </div>

              <h3 className="font-mono text-lg text-[#F5F5F5] font-semibold tracking-tight mb-3">
                {detail.name}
              </h3>

              <p className="text-sm text-[#8A8A8A] leading-relaxed mb-6">
                {detail.description}
              </p>

              <div className="space-y-3 pt-2">
                <span className="font-mono text-[11px] text-[#F5F5F5] tracking-wide block uppercase">
                  Technical Specifications
                </span>
                {detail.specs.map((spec, idx) => (
                  <div key={idx} className="flex items-start space-x-2.5 text-xs font-mono text-[#AAAAAA]">
                    <span className="text-[#34D399] mt-0.5">›</span>
                    <span>{spec}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Research Disclaimer note */}
            <div className="mt-8 pt-4 border-t border-[#1C1C1C] font-mono text-[11px] text-[#666666] flex items-center space-x-2">
              <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
              <span>Intended architectural topology • Active research & synthesis</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
