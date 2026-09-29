import React, { useState } from 'react';
import { Binary, Code2 } from 'lucide-react';

interface CapabilityItem {
  id: string;
  tag: string;
  title: string;
  summary: string;
  details: string[];
  techSpec: string;
  codeSnippet: string;
}

const CAPABILITIES: CapabilityItem[] = [
  {
    id: 'data',
    tag: 'MODULE_01',
    title: 'DATA',
    summary: 'Columnar and structured data processing designed for zero-copy streaming.',
    details: [
      'Dense columnar memory chunking with bitmask null tracking',
      'Predicates compiled directly into vectorized scanning passes',
      'Zero serialization round-trips when reading from Arrow IPC buffers',
    ],
    techSpec: 'Memory layout: Apache Arrow compatible chunked contiguous buffers',
    codeSnippet: `# Columnar streaming pass without full memory load
import openkl as kl

# Expression is compiled into an optimized DAG
stream = kl.scan_ipc("telemetry_stream.arrow") \\
    .filter(kl.col("latency_ms") > 120.0) \\
    .select(["device_id", "timestamp", "metric_val"])`,
  },
  {
    id: 'compute',
    tag: 'MODULE_02',
    title: 'COMPUTE',
    summary: 'High-performance computational execution graph and parallel kernels.',
    details: [
      'Auto-vectorized mathematical operations via AVX-512 & NEON',
      'Lock-free work-stealing threadpool scheduler minimizing synchronization latency',
      'Pipelined operator fusing eliminating intermediate buffer allocations',
    ],
    techSpec: 'Kernel throughput: hardware SIMD register saturation',
    codeSnippet: `# Pipelined operator graph execution
plan = kl.ExecutionPlan()
plan.add_kernel("rolling_ewma", window=64, alpha=0.15)
plan.add_kernel("vector_normalize", axis=1)

# Runs in single-pass fused threadpool
result = plan.execute(buffer)`,
  },
  {
    id: 'memory',
    tag: 'MODULE_03',
    title: 'MEMORY',
    summary: 'Memory-aware infrastructure for demanding, memory-constrained workloads.',
    details: [
      '64-byte aligned custom arena allocator tuned for modern CPU cache lines',
      'Buffer recycling pools preventing OS memory page reclamation overhead',
      'Zero-copy memory slicing and shared references across thread boundaries',
    ],
    techSpec: 'Allocation overhead: < 8ns for pooled buffer acquisition',
    codeSnippet: `# Arena allocation with zero heap fragmentation
arena = kl.MemoryArena(pool_size_mb=4096, alignment=64)

# Buffers borrow memory directly from pre-allocated slabs
buf_a = arena.alloc_tensor([1000000], dtype=kl.float64)
# Automatic reuse upon scope release`,
  },
  {
    id: 'acceleration',
    tag: 'MODULE_04',
    title: 'ACCELERATION',
    summary: 'Research toward heterogeneous CPU and GPU computing abstractions.',
    details: [
      'Device-agnostic execution handles spanning CPU threads and GPU streams',
      'Asynchronous DMA transfers overlapped with host compute kernels',
      'Exploratory compilation targeting unified memory architectures',
    ],
    techSpec: 'Research target: unified device memory & asynchronous dispatch',
    codeSnippet: `# Experimental heterogeneous dispatch
device = kl.select_device(preference=["cuda", "metal", "host_cpu"])

with kl.AsyncStream(device) as stream:
    stream.stage(tensor_data)
    stream.dispatch_kernel("matrix_dequantize_f16")
    stream.sync_fence()`,
  },
  {
    id: 'python',
    tag: 'MODULE_05',
    title: 'PYTHON',
    summary: 'Python-native interfaces over performance-oriented systems infrastructure.',
    details: [
      'Minimal C-API / Rust FFI bridge with near-zero function invocation overhead',
      'Full Python buffer protocol and __array_interface__ compatibility',
      'Intuitive fluent API designed for data engineers and researchers',
    ],
    techSpec: 'Interoperability: PyCapsule, DLPack, NumPy & Arrow C Data interface',
    codeSnippet: `# Direct interoperability with NumPy & Torch without copying
np_array = np.random.randn(1000, 1000)
kl_tensor = kl.from_numpy(np_array) # Zero-copy pointer wrap

# Export back to any modern framework
dlpack_handle = kl_tensor.to_dlpack()`,
  },
];

export const CapabilitiesGrid: React.FC = () => {
  const [selectedId, setSelectedId] = useState<string>('data');
  const activeCap = CAPABILITIES.find((c) => c.id === selectedId) || CAPABILITIES[0];

  return (
    <section id="capabilities" className="relative py-28 px-4 sm:px-6 lg:px-8 border-t border-[#1C1C1C] bg-[#050505]">
      <div className="max-w-7xl mx-auto">
        {/* Section Header */}
        <div className="max-w-3xl mb-16">
          <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-3">
            <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
            <span>CORE SUBSYSTEMS & CAPABILITIES</span>
          </div>
          <h2 className="text-3xl sm:text-4xl md:text-5xl font-mono font-medium tracking-tight text-[#F5F5F5]">
            SYSTEMS ARCHITECTURE PRIMITIVES.
          </h2>
          <p className="mt-4 text-base sm:text-lg text-[#8A8A8A]">
            Engineered as one coherent infrastructure system rather than disconnected components. Each capability is built from the ground up for minimal latency and maximum cache throughput.
          </p>
        </div>

        {/* Unified Technical Interface Container */}
        <div className="border border-[#222222] rounded-lg bg-[#0A0A0A] overflow-hidden">
          {/* Top Tabs Bar */}
          <div className="flex border-b border-[#222222] overflow-x-auto scrollbar-none bg-[#0E0E0E]">
            {CAPABILITIES.map((cap) => {
              const isSelected = cap.id === selectedId;
              return (
                <button
                  key={cap.id}
                  onClick={() => setSelectedId(cap.id)}
                  className={`flex items-center space-x-2.5 px-6 py-4 font-mono text-xs tracking-wider transition whitespace-nowrap border-r border-[#1E1E1E] last:border-r-0 cursor-pointer ${
                    isSelected
                      ? 'bg-[#141414] text-[#F5F5F5] border-b-2 border-b-[#34D399]'
                      : 'text-[#8A8A8A] hover:text-[#CCCCCC] hover:bg-[#111111]'
                  }`}
                >
                  <span className={`text-[10px] ${isSelected ? 'text-[#34D399]' : 'text-[#555555]'}`}>
                    {cap.tag}
                  </span>
                  <span className="font-semibold">{cap.title}</span>
                </button>
              );
            })}
          </div>

          {/* Module Deep-Dive Content */}
          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[#1E1E1E]">
            {/* Left Column: Conceptual Details (7 cols) */}
            <div className="lg:col-span-7 p-6 sm:p-10 flex flex-col justify-between">
              <div>
                <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
                  <span>{activeCap.tag} // SPECIFICATION</span>
                </div>
                <h3 className="text-2xl sm:text-3xl font-mono font-semibold text-[#F5F5F5] tracking-tight mb-4">
                  {activeCap.title} SUBSYSTEM
                </h3>
                <p className="text-base text-[#AAAAAA] leading-relaxed mb-8">
                  {activeCap.summary}
                </p>

                <div className="space-y-4 mb-8">
                  <span className="font-mono text-xs text-[#8A8A8A] uppercase tracking-wider block">
                    Core Architectural Properties
                  </span>
                  {activeCap.details.map((detail, idx) => (
                    <div key={idx} className="flex items-start space-x-3 text-sm text-[#CCCCCC]">
                      <div className="w-4 h-4 rounded bg-[#161616] border border-[#2B2B2B] flex items-center justify-center text-[#34D399] font-mono text-[10px] mt-0.5 shrink-0">
                        {idx + 1}
                      </div>
                      <span className="leading-snug">{detail}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="pt-6 border-t border-[#1C1C1C] flex items-center space-x-2 font-mono text-xs text-[#666666]">
                <Binary className="w-4 h-4 text-[#34D399]" />
                <span>{activeCap.techSpec}</span>
              </div>
            </div>

            {/* Right Column: Code Paradigm / Technical Snapshot (5 cols) */}
            <div className="lg:col-span-5 bg-[#070707] p-6 sm:p-8 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between pb-3 border-b border-[#1E1E1E] mb-4">
                  <div className="flex items-center space-x-2">
                    <Code2 className="w-3.5 h-3.5 text-[#8A8A8A]" />
                    <span className="font-mono text-xs text-[#8A8A8A]">
                      openkl_core_api_preview.py
                    </span>
                  </div>
                  <span className="font-mono text-[10px] text-[#34D399] bg-[#12241C] px-1.5 py-0.5 rounded border border-[#224A37]">
                    SYNTAX PREVIEW
                  </span>
                </div>

                <div className="font-mono text-xs text-[#CCCCCC] overflow-x-auto p-4 rounded bg-[#0A0A0A] border border-[#1A1A1A] leading-relaxed">
                  <pre className="whitespace-pre">
                    <code>{activeCap.codeSnippet}</code>
                  </pre>
                </div>
              </div>

              <div className="mt-6 pt-4 border-t border-[#1E1E1E] font-mono text-[11px] text-[#777777] flex items-center justify-between">
                <span>API Status: Experimental Preview</span>
                <span className="text-[#34D399]">Aqwel AI Lab</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
