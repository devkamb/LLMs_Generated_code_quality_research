import { create } from 'zustand';
import { translateCode, TranslateRequest, TranslateResponse } from '@/lib/api';

interface AppState {
  sourceCode: string;
  translatedCode: string;
  targetLang: string;
  detectedLang: string;
  translationResult: TranslateResponse | null;
  isLoading: boolean;
  error: string | null;
  mode: "Live" | "Mock";
  setSourceCode: (code: string) => void;
  setTargetLang: (lang: string) => void;
  setDetectedLang: (lang: string) => void;
  setMode: (mode: "Live" | "Mock") => void;
  handleTranslate: () => Promise<void>;
}

export const useAppStore = create<AppState>((set, get) => ({
  sourceCode: '',
  translatedCode: '',
  targetLang: 'Python (JAX)',
  detectedLang: '—',
  translationResult: null,
  isLoading: false,
  error: null,
  mode: "Mock",

  setSourceCode: (code: string) => set({ sourceCode: code }),
  setTargetLang: (lang: string) => set({ targetLang: lang }),
  setDetectedLang: (lang: string) => set({ detectedLang: lang }),
  setMode: (mode: "Live" | "Mock") => set({ mode: mode }),

  handleTranslate: async () => {
    const { sourceCode, detectedLang, targetLang, mode } = get();
    if (!sourceCode) return;

    set({ isLoading: true, error: null });

    try {
      const req: TranslateRequest = {
        source: sourceCode,
        source_lang: detectedLang === '—' ? null : detectedLang,
        target_lang: targetLang,
      };
      const result = await translateCode(req, mode);
      set({
        translationResult: result,
        translatedCode: result.translated,
        isLoading: false,
      });
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'An unknown error occurred';
      set({ error: errorMessage, isLoading: false });
    }
  },
}));
