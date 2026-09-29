import { useState } from 'react';
import { Navbar } from './components/Navbar';
import { Hero } from './components/Hero';
import { ArchitectureDiagram } from './components/ArchitectureDiagram';
import { VerticalStack } from './components/VerticalStack';
import { CapabilitiesGrid } from './components/CapabilitiesGrid';
import { DevelopmentDashboard } from './components/DevelopmentDashboard';
import { TerminalElement } from './components/TerminalElement';
import { WhitepaperShowcase } from './components/WhitepaperShowcase';
import { Footer } from './components/Footer';
import { PaperModal } from './components/PaperModal';

export function App() {
  const [isPaperModalOpen, setIsPaperModalOpen] = useState(false);

  const handleOpenPaper = () => {
    setIsPaperModalOpen(true);
  };

  const handleClosePaper = () => {
    setIsPaperModalOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#050505] text-[#F5F5F5] font-sans selection:bg-[#34D399] selection:text-[#050505] overflow-x-hidden">
      {/* Top Header */}
      <Navbar onOpenPaper={handleOpenPaper} />

      {/* Hero 100vh Immersive Environment */}
      <Hero onOpenPaper={handleOpenPaper} />

      {/* Main Systems Architecture Container */}
      <ArchitectureDiagram />

      {/* Beyond the Dataframe & Data Stack Vertical Architecture */}
      <VerticalStack />

      {/* Connected Subsystems Capabilities Interface */}
      <CapabilitiesGrid />

      {/* Engineering Laboratory Development Dashboard */}
      <DevelopmentDashboard />

      {/* Conceptual CLI Terminal Element */}
      <TerminalElement />

      {/* Technical Whitepaper Section */}
      <WhitepaperShowcase onOpenPaper={handleOpenPaper} />

      {/* Aqwel AI Section & Footer */}
      <Footer onOpenPaper={handleOpenPaper} />

      {/* Embedded Whitepaper Viewer & Download Modal */}
      <PaperModal isOpen={isPaperModalOpen} onClose={handleClosePaper} />
    </div>
  );
}

export default App;
