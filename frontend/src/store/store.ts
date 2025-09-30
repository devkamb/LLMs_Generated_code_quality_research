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
  setSourceCode: (code: string) => void;
  setTargetLang: (lang: string) => void;
  setDetectedLang: (lang: string) => void;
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

  setSourceCode: (code: string) => set({ sourceCode: code }),
  setTargetLang: (lang: string) => set({ targetLang: lang }),
  setDetectedLang: (lang: string) => set({ detectedLang: lang }),

  handleTranslate: async () => {
    const { sourceCode, detectedLang, targetLang } = get();
    if (!sourceCode) return;

    set({ isLoading: true, error: null });

    try {
      const req: TranslateRequest = {
        source: sourceCode,
        source_lang: detectedLang === '—' ? null : detectedLang,
        target_lang: targetLang,
      };
      const result = await translateCode(req);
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
