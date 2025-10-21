'use client';

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { useToast } from "@/components/Toast";
import { detectLanguage } from "@/lib/language-detection";
import { Code2, ArrowRight, Sparkles, FileCode, LogOut, History } from "lucide-react";
import Link from "next/link";

export default function Home() {
  const router = useRouter();
  const { isAuthenticated, logout } = useAppStore();
  const toast = useToast();

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
    }
  }, [isAuthenticated, router]);

  const {
    sourceCode,
    translatedCode,
    targetLang,
    detectedLang,
    isLoading,
    error,
    setSourceCode,
    setTargetLang,
    setDetectedLang,
    handleTranslate,
  } = useAppStore();

  const targetLanguages = [
    "Python (JAX)",
    "Python (PyTorch)",
    "TensorFlow",
    "JavaScript/TypeScript",
    "C++",
    "Java",
    "Go",
    "Rust",
  ];

  useEffect(() => {
    const handler = setTimeout(() => {
      const language = detectLanguage(sourceCode);
      setDetectedLang(language);
    }, 300);

    return () => {
      clearTimeout(handler);
    };
  }, [sourceCode, setDetectedLang]);

  const onTranslate = async () => {
    await handleTranslate();
    const state = useAppStore.getState();
    if (!state.error) {
      toast.success("Translation completed successfully!");
      router.push("/results");
    }
  };

  const handleLogout = () => {
    logout();
    toast.info("Logged out successfully");
    router.push("/login");
  };

  useEffect(() => {
    if (error) {
      toast.error(error);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [error]);

  if (!isAuthenticated) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    );
  }

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen flex flex-col">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <Code2 className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-white">Code Translator</h1>
                <p className="text-sm text-purple-300">AI-Powered Framework Translation</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Link
                href="/history"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <History className="w-4 h-4" />
                History
              </Link>
              <button
                onClick={handleLogout}
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <LogOut className="w-4 h-4" />
                Logout
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-grow container mx-auto px-4 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 h-full">
          {/* Left Panel - Source Code */}
          <div className="flex flex-col h-full">
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-t-xl p-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <FileCode className="w-5 h-5 text-purple-400" />
                  <h2 className="font-semibold text-white">Source Code</h2>
                </div>
                <div className="flex items-center gap-2 text-sm">
                  <span className="text-white/60">Detected:</span>
                  <span className="px-3 py-1 bg-purple-500/20 text-purple-300 rounded-full font-medium">
                    {detectedLang || "Unknown"}
                  </span>
                </div>
              </div>
            </div>
            <div className="flex-grow backdrop-blur-sm bg-black/20 border-x border-b border-white/10 rounded-b-xl overflow-hidden">
              <textarea
                className="w-full h-full bg-transparent p-6 resize-none font-mono text-sm text-white placeholder:text-white/30 focus:outline-none"
                placeholder="Paste your code here...&#10;&#10;Try pasting PyTorch, TensorFlow, or any ML framework code to translate!"
                value={sourceCode}
                onChange={(e) => setSourceCode(e.target.value)}
              ></textarea>
            </div>
          </div>

          {/* Right Panel - Translated Code */}
          <div className="flex flex-col h-full">
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-t-xl p-4">
              <div className="flex items-center gap-2">
                <Sparkles className="w-5 h-5 text-pink-400" />
                <h2 className="font-semibold text-white">Translated Code</h2>
              </div>
            </div>
            <div className="flex-grow backdrop-blur-sm bg-black/20 border-x border-b border-white/10 rounded-b-xl overflow-hidden">
              <textarea
                className="w-full h-full bg-transparent p-6 resize-none font-mono text-sm text-white placeholder:text-white/30 focus:outline-none"
                placeholder="Your translated code will appear here...&#10;&#10;Select a target language and click Translate!"
                value={translatedCode}
                readOnly
              ></textarea>
            </div>
          </div>
        </div>

        {/* Control Panel */}
        <div className="mt-6 backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
          <div className="flex flex-col md:flex-row items-center gap-4">
            <div className="flex items-center gap-3 flex-grow">
              <label htmlFor="target-lang" className="text-white font-medium whitespace-nowrap">
                Translate to:
              </label>
              <select
                id="target-lang"
                className="flex-grow md:flex-grow-0 md:min-w-[250px] bg-white/10 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                value={targetLang}
                onChange={(e) => setTargetLang(e.target.value)}
              >
                {targetLanguages.map((lang) => (
                  <option key={lang} value={lang} className="bg-slate-800">
                    {lang}
                  </option>
                ))}
              </select>
            </div>
            
            <button
              className="w-full md:w-auto bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-3 px-8 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2 transition-all duration-200 shadow-lg shadow-purple-500/25 hover:shadow-purple-500/40"
              onClick={onTranslate}
              disabled={!sourceCode || isLoading}
            >
              {isLoading ? (
                <>
                  <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  <span>Translating...</span>
                </>
              ) : (
                <>
                  <span>Translate Code</span>
                  <ArrowRight className="w-5 h-5" />
                </>
              )}
            </button>
          </div>
        </div>

        {/* View Results Button */}
        {translatedCode && (
          <div className="mt-6 text-center">
            <button
              onClick={() => router.push("/results")}
              className="px-6 py-3 backdrop-blur-sm bg-white/10 hover:bg-white/20 border border-white/20 text-white rounded-lg transition-all duration-200"
            >
              View Detailed Results →
            </button>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="backdrop-blur-sm bg-white/5 border-t border-white/10 py-4">
        <div className="container mx-auto px-4 text-center text-sm text-white/60">
          <p>Powered by OpenAI GPT Models • Iowa State University COMS 4020</p>
        </div>
      </footer>
    </div>
  );
}
