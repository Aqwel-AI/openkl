import { useState, useEffect } from 'react';
import { ArrowUpRight, Mail, ArrowLeft, Clock } from 'lucide-react';
import { OpenKLCircuit } from './components/OpenKLCircuit';
import { DevDayTokens } from './components/DevDayTokens';
import { GithubIcon } from './components/GithubIcon';
import { Playground } from './components/Playground';

type Page = 'home' | 'about' | 'papers' | 'playground';

export function App() {
  const [currentPage, setCurrentPage] = useState<Page>(() => {
    if (typeof window !== 'undefined') {
      const path = window.location.pathname.toLowerCase();
      if (path === '/papers' || path === '/papers/') return 'papers';
      if (path === '/about' || path === '/about/') return 'about';
      if (path === '/playground' || path === '/playground/') return 'playground';
      const hash = window.location.hash.toLowerCase();
      if (hash === '#papers') return 'papers';
      if (hash === '#about') return 'about';
      if (hash === '#playground') return 'playground';
    }
    return 'home';
  });

  useEffect(() => {
    const handlePopState = () => {
      const path = window.location.pathname.toLowerCase();
      if (path === '/papers' || path === '/papers/') {
        setCurrentPage('papers');
      } else if (path === '/about' || path === '/about/') {
        setCurrentPage('about');
      } else if (path === '/playground' || path === '/playground/') {
        setCurrentPage('playground');
      } else {
        const hash = window.location.hash.toLowerCase();
        if (hash === '#papers') setCurrentPage('papers');
        else if (hash === '#about') setCurrentPage('about');
        else if (hash === '#playground') setCurrentPage('playground');
        else setCurrentPage('home');
      }
    };

    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const navigateTo = (page: Page) => {
    setCurrentPage(page);
    const path = page === 'home' ? '/' : `/${page}`;
    window.history.pushState({ page }, '', path);
  };

  return (
    <main className="h-screen w-screen overflow-hidden bg-[#000000] text-[#F5F5F5] font-sans flex flex-col justify-between select-none relative">
      {/* Background subtle technical grid */}
      <div className="absolute inset-0 tech-grid-pattern opacity-25 pointer-events-none" />

      {/* Floating OpenAI DevDay Geometric Character Tokens */}
      {currentPage === 'home' && <DevDayTokens />}

      {/* TOP HEADER: ONLY 'OpenKL' on left, 'About us' and 'Papers' on right */}
      <header className="relative z-20 w-full px-6 sm:px-10 py-5 flex items-center justify-between border-b border-[#141414]">
        {/* Brand: ONLY OpenKL */}
        <button
          onClick={() => navigateTo('home')}
          className="font-mono text-lg sm:text-xl font-bold tracking-tight text-[#FFFFFF] hover:text-[#00D26A] transition cursor-pointer"
        >
          OpenKL
        </button>

        {/* Navigation: About us, Papers, GitHub */}
        <nav className="flex items-center space-x-6 sm:space-x-8 font-mono text-xs">
          <button
            onClick={() => navigateTo('about')}
            className={`transition cursor-pointer ${
              currentPage === 'about'
                ? 'text-[#00D26A] font-semibold'
                : 'text-[#8A8A8A] hover:text-[#FFFFFF]'
            }`}
          >
            About us
          </button>

          <button
            onClick={() => navigateTo('papers')}
            className={`transition cursor-pointer ${
              currentPage === 'papers'
                ? 'text-[#00D26A] font-semibold'
                : 'text-[#8A8A8A] hover:text-[#FFFFFF]'
            }`}
          >
            Papers
          </button>

          <button
            onClick={() => navigateTo('playground')}
            className={`transition cursor-pointer ${
              currentPage === 'playground'
                ? 'text-[#00D26A] font-semibold'
                : 'text-[#8A8A8A] hover:text-[#FFFFFF]'
            }`}
          >
            Playground
          </button>

          <a
            href="https://github.com/AkselAghajanyan/openkl"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center space-x-1 text-[#8A8A8A] hover:text-[#FFFFFF] transition"
          >
            <GithubIcon className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">GitHub</span>
            <ArrowUpRight className="w-2.5 h-2.5 opacity-60" />
          </a>
        </nav>
      </header>

      {/* CENTER / HERO CONTENT (EXACT OPENAI DEVDAY MAIN SECTION STYLE) */}
      {currentPage === 'home' && (
        <section className="relative z-10 flex-1 flex flex-col items-center justify-center text-center px-4 max-w-4xl mx-auto my-auto py-2 sm:py-4">
          {/* Main Title matching "OpenAI DevDay [2026]" */}
          <h1 className="text-4xl sm:text-6xl md:text-7xl font-sans font-medium tracking-[-0.03em] text-[#FFFFFF] flex items-center justify-center flex-wrap gap-x-3.5 leading-tight">
            <span>OpenKL</span>
            <span className="text-[#00D26A]">In Development</span>
            <span className="text-[#A855F7] font-mono tracking-tight font-normal">
              [2026]
            </span>
          </h1>

          {/* Subtext matching DevDay editorial 2-line layout */}
          <p className="mt-4 sm:mt-5 text-sm sm:text-base md:text-lg text-[#AAAAAA] max-w-xl font-normal leading-relaxed">
            Next-generation high-performance data engineering and scientific computing,
            engineered for memory-aware execution graphs and zero-copy primitives.
          </p>

          {/* Pill Actions matching DevDay "Watch live" button */}
          <div className="mt-7 sm:mt-8 flex flex-wrap items-center justify-center gap-3">
            <button
              onClick={() => navigateTo('playground')}
              className="rounded-full px-7 py-2.5 bg-[#00D26A] hover:bg-[#00B85C] text-black font-semibold text-sm transition shadow-lg cursor-pointer flex items-center space-x-1.5"
            >
              <span>Launch Playground</span>
            </button>

            <button
              onClick={() => navigateTo('papers')}
              className="rounded-full px-6 py-2.5 bg-white text-black font-medium text-sm hover:bg-[#E5E5E5] transition shadow-lg cursor-pointer"
            >
              Explore Papers
            </button>

            <a
              href="mailto:aksel.aghajanyan@aqwel.ai"
              className="rounded-full px-6 py-2.5 bg-[#141414] hover:bg-[#1E1E1E] border border-[#2A2A2A] text-white text-sm transition"
            >
              Inquire: Pilot
            </a>

            <a
              href="https://github.com/AkselAghajanyan/openkl"
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-full px-5 py-2.5 bg-[#0A0A0A] hover:bg-[#141414] border border-[#222222] text-[#8A8A8A] hover:text-[#FFFFFF] text-sm transition flex items-center space-x-1.5"
            >
              <GithubIcon className="w-3.5 h-3.5" />
              <span>GitHub</span>
            </a>
          </div>
        </section>
      )}

      {/* PAPERS PAGE: DEDICATED VIEW WITH 'COMING SOON' */}
      {currentPage === 'papers' && (
        <section className="relative z-10 flex-1 flex flex-col items-center justify-center text-center px-4 max-w-3xl mx-auto my-auto py-2 sm:py-4">
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-[#0A0A0A] border border-[#222222] text-[11px] font-mono text-[#00D26A] mb-5">
            <Clock className="w-3 h-3" />
            <span>RESEARCH PUBLICATIONS</span>
          </div>

          <h1 className="text-4xl sm:text-6xl md:text-7xl font-sans font-medium tracking-[-0.03em] text-[#FFFFFF] leading-[1.04]">
            PAPERS <span className="text-[#00D26A]">COMING SOON.</span>
          </h1>

          <p className="mt-4 sm:mt-5 text-sm sm:text-base md:text-lg text-[#8A8A8A] max-w-xl font-light leading-relaxed">
            Technical whitepapers, architecture specifications, and benchmark evaluations will be published here upon public release.
          </p>

          <div className="mt-6 p-4 rounded-lg bg-[#0A0A0A] border border-[#1E1E1E] max-w-md w-full text-left font-mono text-xs space-y-1.5 text-[#AAAAAA]">
            <div className="text-[10px] text-[#00D26A] uppercase tracking-wider font-semibold">
              FORTHCOMING PUBLICATION
            </div>
            <div className="text-[#F5F5F5] font-medium text-sm">
              OpenKL: High-Performance Data Engineering & Scientific Computing Infrastructure
            </div>
            <div className="text-[11px] text-[#666666]">
              Aksel Aghajanyan • Aqwel AI Research Group
            </div>
          </div>

          <div className="mt-7">
            <button
              onClick={() => navigateTo('home')}
              className="inline-flex items-center space-x-2 text-xs font-mono text-[#8A8A8A] hover:text-[#FFFFFF] transition cursor-pointer"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Back to OpenKL</span>
            </button>
          </div>
        </section>
      )}

      {/* ABOUT US PAGE */}
      {currentPage === 'about' && (
        <section className="relative z-10 flex-1 flex flex-col items-center justify-center text-center px-4 max-w-3xl mx-auto my-auto py-2 sm:py-4">
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-[#0A0A0A] border border-[#222222] text-[11px] font-mono text-[#8A8A8A] mb-5">
            <span className="w-1.5 h-1.5 rounded-full bg-[#00D26A] animate-pulse-slow"></span>
            <span>AQWEL AI RESEARCH LAB</span>
          </div>

          <h1 className="text-4xl sm:text-6xl md:text-7xl font-sans font-medium tracking-[-0.03em] text-[#FFFFFF] leading-[1.04]">
            ABOUT <span className="text-[#00D26A]">OPENKL.</span>
          </h1>

          <p className="mt-4 sm:mt-5 text-sm sm:text-base md:text-lg text-[#CCCCCC] max-w-2xl font-light leading-relaxed">
            OpenKL is an experimental infrastructure foundation for next-generation data science, high-performance columnar execution, and scientific computing.
          </p>

          <p className="mt-3 text-xs sm:text-sm text-[#8A8A8A] max-w-xl font-light leading-relaxed">
            Developed by <span className="text-[#F5F5F5] font-medium">Aqwel AI</span>, founded by <span className="text-[#F5F5F5] font-medium">Aksel Aghajanyan</span>. Focused on low-overhead memory allocators, SIMD execution graphs, and zero-copy data interoperability beneath the modern Python data stack.
          </p>

          <div className="mt-6 flex items-center space-x-3 font-mono text-xs">
            <a
              href="mailto:aksel.aghajanyan@aqwel.ai"
              className="inline-flex items-center space-x-2 px-4 py-2 rounded bg-[#0E0E0E] border border-[#222222] text-[#00D26A] hover:bg-[#161616] transition"
            >
              <Mail className="w-3.5 h-3.5" />
              <span>aksel.aghajanyan@aqwel.ai</span>
            </a>
            <button
              onClick={() => navigateTo('home')}
              className="inline-flex items-center space-x-1.5 px-3 py-2 text-[#8A8A8A] hover:text-[#FFFFFF] transition cursor-pointer"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Back</span>
            </button>
          </div>
        </section>
      )}

      {/* PLAYGROUND PAGE: INTERACTIVE WASM & WEBGPU ENGINE */}
      {currentPage === 'playground' && (
        <Playground onBack={() => navigateTo('home')} />
      )}

      {/* FOOTER & VECTOR GRAPHIC (EXACTLY MATCHING OPENAI DEVDAY FOOTER) */}
      <footer className="relative z-10 w-full flex flex-col justify-end pt-2 pb-0">
        {/* Sleek Minimal Meta Bar without icon */}
        <div className="max-w-7xl mx-auto w-full px-6 sm:px-10 pb-4 flex items-center justify-between font-sans text-[13px] sm:text-sm text-[#999999]">
          {/* Left: Pure Text Aqwel AI Copyright (without icon) */}
          <span className="text-[#F5F5F5] font-normal tracking-[-0.01em]">
            Aqwel AI © 2026
          </span>

          {/* Right: Meta Links */}
          <div className="flex items-center space-x-6 sm:space-x-8">
            <button
              onClick={() => navigateTo('about')}
              className={`hover:text-[#FFFFFF] transition cursor-pointer ${
                currentPage === 'about' ? 'text-[#00D26A]' : 'text-[#999999]'
              }`}
            >
              About us
            </button>
            <button
              onClick={() => navigateTo('papers')}
              className={`hover:text-[#00D26A] transition cursor-pointer ${
                currentPage === 'papers' ? 'text-[#00D26A]' : 'text-[#999999]'
              }`}
            >
              Papers
            </button>
            <button
              onClick={() => navigateTo('playground')}
              className={`hover:text-[#00D26A] transition cursor-pointer ${
                currentPage === 'playground' ? 'text-[#00D26A]' : 'text-[#999999]'
              }`}
            >
              Playground
            </button>
            <a
              href="https://github.com/AkselAghajanyan/openkl"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#FFFFFF] transition"
            >
              GitHub
            </a>
          </div>
        </div>

        {/* Monumental OPENKL Circuit Vector Graphic */}
        <div className="w-full max-w-6xl mx-auto px-4 overflow-hidden">
          <OpenKLCircuit className="w-full h-24 sm:h-32 md:h-40 lg:h-48 transform translate-y-3" />
        </div>
      </footer>
    </main>
  );
}

export default App;
