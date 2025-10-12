"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { detectLanguage } from "@/lib/language-detection";

export default function Home() {
  const router = useRouter();
  const {
    sourceCode,
    translatedCode,
    targetLang,
    detectedLang,
    isLoading,
    error,
    translationResult,
    mode,
    setSourceCode,
    setTargetLang,
    setDetectedLang,
    setMode,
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
  };

  return (
    <div className="bg-gray-900 text-white min-h-screen flex flex-col p-4">
      <header className="flex items-center justify-between text-2xl font-bold py-4">
        <h1>Code Translator</h1>
        <button onClick={() => router.push("/login")} className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded-md text-sm">
          Login
        </button>
      </header>

      <main className="flex-grow grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Left Panel (Input) */}
        <div className="flex flex-col">
          <div className="bg-gray-800 p-2 rounded-t-md">
            <h2 className="font-semibold">Source Code</h2>
          </div>
          <textarea
            className="flex-grow bg-gray-700 p-4 rounded-b-md resize-none font-mono text-sm"
            placeholder="Paste your code here..."
            value={sourceCode}
            onChange={(e) => setSourceCode(e.target.value)}
          ></textarea>
          <div className="text-sm text-gray-400 mt-2">
            Detected: <span className="font-semibold text-gray-300">{detectedLang}</span>
          </div>
        </div>

        {/* Right Panel (Output & Controls) */}
        <div className="flex flex-col">
          <div className="bg-gray-800 p-2 rounded-t-md">
            <h2 className="font-semibold">Translated Code</h2>
          </div>
          <textarea
            className="flex-grow bg-gray-700 p-4 rounded-b-md resize-none font-mono text-sm"
            placeholder="Your translated code will appear here..."
            value={translatedCode}
            readOnly
          ></textarea>
          <div className="flex items-center gap-4 mt-2">
            <label htmlFor="target-lang">Translate to</label>
            <select
              id="target-lang"
              className="bg-gray-700 border border-gray-600 rounded-md p-2"
              value={targetLang}
              onChange={(e) => setTargetLang(e.target.value)}
            >
              {targetLanguages.map((lang) => (
                <option key={lang} value={lang}>
                  {lang}
                </option>
              ))}
            </select>
            <label htmlFor="mode">Mode</label>
            <select
              id="mode"
              className="bg-gray-700 border border-gray-600 rounded-md p-2"
              value={mode}
              onChange={(e) => setMode(e.target.value as "Live" | "Mock")}
            >
              <option value="Mock">Mock</option>
              <option value="Live">Live</option>
            </select>
            <button
              className="bg-primary hover:bg-blue-700 text-white font-bold py-3 px-6 rounded-lg text-lg disabled:bg-gray-500 flex items-center"
              onClick={onTranslate}
              disabled={!sourceCode || isLoading}
            >
              {isLoading && (
                <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                </svg>
              )}
              {isLoading ? "Translating..." : "Translate →"}
            </button>
            {translationResult && (
              <button
                onClick={() => router.push("/results")}
                className="bg-gray-600 hover:bg-gray-700 text-white font-bold py-2 px-4 rounded-md ml-4"
              >
                View Results
              </button>
            )}
          </div>
          {error && <div className="text-red-500 mt-2">Error: {error}</div>}
        </div>
      </main>


    </div>
  );
}
