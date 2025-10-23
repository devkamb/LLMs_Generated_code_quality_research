'use client';

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { useToast } from "@/components/Toast";
import { detectLanguage } from "@/lib/language-detection";
import { Code2, ArrowRight, Sparkles, FileCode, LogOut, History, User } from "lucide-react";
import Link from "next/link";
import { translateCode, type TranslateResponse } from "@/lib/api";
import TranslationResult from "@/components/TranslationResult";
import { getLLMInfo } from "@/lib/llm-info";
import CodeEditor from "@/components/CodeEditor";

export default function Home() {
  const router = useRouter();
  const { isAuthenticated, logout, token } = useAppStore();
  const toast = useToast();
  const [sourceCode, setSourceCode] = useState("");
  const [targetLang, setTargetLang] = useState("jax");
  const [detectedLang, setDetectedLang] = useState("pytorch");
  const [isLoading, setIsLoading] = useState(false);
  const [translationResult, setTranslationResult] = useState<TranslateResponse | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
    }
  }, [isAuthenticated, router]);

  const targetLanguages = [
    { value: "jax", label: "JAX", icon: "🔷" },
    { value: "tensorflow", label: "TensorFlow", icon: "🧡" },
    { value: "pytorch", label: "PyTorch", icon: "🔥" },
    { value: "scikit-learn", label: "Scikit-Learn", icon: "📊" },
  ];

  useEffect(() => {
    const handler = setTimeout(() => {
      const language = detectLanguage(sourceCode);
      setDetectedLang(language);
    }, 300);

    return () => {
      clearTimeout(handler);
    };
  }, [sourceCode]);

  const handleTranslate = async () => {
    if (!sourceCode.trim()) {
      toast.warning("Please enter some code to translate");
      return;
    }

    if (!token) {
      toast.error("Please log in to translate code");
      router.push("/login");
      return;
    }

    setIsLoading(true);
    setTranslationResult(null);
    setLastError(null);

    try {
      const result = await translateCode(
        {
          code: sourceCode,
          source_framework: detectedLang,
          target_framework: targetLang,
        },
        token
      );
      
      setTranslationResult(result);
      setLastError(null);
      toast.success("Translation completed successfully!");
    } catch (error) {
      console.error("Translation error:", error);
      const errorMessage = error instanceof Error ? error.message : "Translation failed. Please try again.";
      setLastError(errorMessage);
      
      // Provide more helpful error messages
      if (errorMessage.includes("API key")) {
        toast.error("API key error. Please contact support.");
      } else if (errorMessage.includes("timeout") || errorMessage.includes("timed out")) {
        toast.error("Translation timed out. Your code might be too complex. Try simplifying it.");
      } else if (errorMessage.includes("Unsupported framework")) {
        toast.error("The selected framework is not supported. Please choose JAX, TensorFlow, PyTorch, or Scikit-Learn.");
      } else {
        toast.error(errorMessage);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleLogout = () => {
    logout();
    toast.info("Logged out successfully");
    router.push("/login");
  };

  const handleNewTranslation = () => {
    setTranslationResult(null);
    setSourceCode("");
  };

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
                href="/profile"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <User className="w-4 h-4" />
                Profile
              </Link>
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
        {!translationResult ? (
          <>
            {/* Translation Form */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Left Panel - Source Code */}
              <div className="flex flex-col">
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
                <div className="backdrop-blur-sm bg-black/20 border-x border-b border-white/10 rounded-b-xl overflow-hidden relative h-[400px]">
                  <CodeEditor
                    value={sourceCode}
                    onChange={setSourceCode}
                    placeholder="Paste your code here...&#10;&#10;Try pasting PyTorch, TensorFlow, or any ML framework code to translate!"
                    disabled={isLoading}
                    language={detectedLang}
                    className="h-full"
                  />
                  {isLoading && (
                    <div className="absolute inset-0 bg-black/20 backdrop-blur-sm flex items-center justify-center">
                      <div className="text-white/60 text-sm">Processing...</div>
                    </div>
                  )}
                </div>
              </div>

              {/* Right Panel - Settings */}
              <div className="flex flex-col">
                <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-t-xl p-4">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-pink-400" />
                    <h2 className="font-semibold text-white">Translation Settings</h2>
                  </div>
                </div>
                <div className="backdrop-blur-sm bg-black/20 border-x border-b border-white/10 rounded-b-xl p-6 h-[400px] flex flex-col">
                  <div className="space-y-4 flex-grow">
                    <div>
                      <label htmlFor="target-lang" className="block text-white/80 font-medium mb-2">
                        Target Framework
                      </label>
                      <select
                        id="target-lang"
                        className="w-full bg-white/10 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
                        value={targetLang}
                        onChange={(e) => setTargetLang(e.target.value)}
                        disabled={isLoading}
                      >
                        {targetLanguages.map((lang) => (
                          <option key={lang.value} value={lang.value} className="bg-slate-800">
                            {lang.icon} {lang.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="pt-4">
                      <p className="text-sm text-white/60 mb-4">
                        Using <span className="text-purple-300 font-semibold">GPT-4.1</span> with fine-tuned models for framework translation
                      </p>
                    </div>
                  </div>

                  {isLoading && (
                    <div className="p-3 bg-purple-500/20 border border-purple-500/30 rounded-lg">
                      <p className="text-sm text-purple-200 text-center">
                        🤖 AI is analyzing and translating your code...
                      </p>
                    </div>
                  )}

                  {lastError && !isLoading && (
                    <div className="p-3 bg-red-500/20 border border-red-500/30 rounded-lg flex items-center justify-between">
                      <p className="text-sm text-red-200">
                        ⚠️ {lastError}
                      </p>
                      <button
                        onClick={handleTranslate}
                        className="ml-2 px-3 py-1 bg-red-500/30 hover:bg-red-500/40 text-red-100 rounded text-sm transition-colors"
                      >
                        Retry
                      </button>
                    </div>
                  )}

                  <button
                    className="w-full bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-4 px-8 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2 transition-all duration-200 shadow-lg shadow-purple-500/25"
                    onClick={handleTranslate}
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
            </div>
          </>
        ) : (
          <>
            {/* Translation Results */}
            <div className="mb-6 flex items-center justify-between">
              <h2 className="text-2xl font-bold text-white">Translation Results</h2>
              <button
                onClick={handleNewTranslation}
                className="px-6 py-2 backdrop-blur-sm bg-white/10 hover:bg-white/20 border border-white/20 text-white rounded-lg transition-all duration-200"
              >
                New Translation
              </button>
            </div>
            <TranslationResult result={translationResult} originalCode={sourceCode} />
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="backdrop-blur-sm bg-white/5 border-t border-white/10 py-4 mt-8">
        <div className="container mx-auto px-4 text-center text-sm text-white/60">
          <p>Powered by {getLLMInfo().name} • Iowa State University COMS 4020</p>
        </div>
      </footer>
    </div>
  );
}
