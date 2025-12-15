import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { translateCode, TranslateRequest, TranslateResponse, loginUser, registerUser, LoginRequest, RegisterRequest, getUserProfile, User } from '@/lib/api';

interface AppState {
  sourceCode: string;
  translatedCode: string;
  targetLang: string;
  detectedLang: string;
  translationResult: TranslateResponse | null;
  isLoading: boolean;
  error: string | null;
  user: User | null;
  token: string | null;
  isAuthenticated: boolean;
  setSourceCode: (code: string) => void;
  setTargetLang: (lang: string) => void;
  setDetectedLang: (lang: string) => void;
  handleTranslate: () => Promise<void>;
  login: (credentials: LoginRequest) => Promise<void>;
  logout: () => void;
  register: (userInfo: RegisterRequest) => Promise<void>;
}

export const useAppStore = create<AppState>()(
  persist(
    (set, get) => ({
      sourceCode: '',
      translatedCode: '',
      targetLang: 'Python (JAX)',
      detectedLang: '—',
      translationResult: null,
      isLoading: false,
      error: null,
      user: null,
      token: null,
      isAuthenticated: false,

      setSourceCode: (code: string) => set({ sourceCode: code }),
      setTargetLang: (lang: string) => set({ targetLang: lang }),
      setDetectedLang: (lang: string) => set({ detectedLang: lang }),

      handleTranslate: async () => {
        const { sourceCode, detectedLang, targetLang, token } = get();
        if (!sourceCode || !token) {
          set({ error: 'Please provide source code and ensure you are logged in' });
          return;
        }

        set({ isLoading: true, error: null });

        try {
          const req: TranslateRequest = {
            code: sourceCode,
            source_framework: detectedLang === '—' ? null : detectedLang,
            target_framework: targetLang,
          };
          const result = await translateCode(req, token);
          set({
            translationResult: result,
            translatedCode: result.generated_code,
            isLoading: false,
            error: null,
          });
        } catch (err) {
          const errorMessage = err instanceof Error ? err.message : 'Failed to translate code. Please try again.';
          set({ error: errorMessage, isLoading: false });
        }
      },

      login: async (credentials) => {
        set({ isLoading: true, error: null });
        try {
          const response = await loginUser(credentials);
          const userProfile = await getUserProfile(response.access_token);
          set({ token: response.access_token, user: userProfile, isAuthenticated: true, isLoading: false, error: null });
        } catch (err) {
          const errorMessage = err instanceof Error ? err.message : 'Login failed. Please check your credentials.';
          set({ error: errorMessage, isLoading: false });
        }
      },

      logout: () => {
        set({ user: null, token: null, isAuthenticated: false });
      },

      register: async (userInfo) => {
        set({ isLoading: true, error: null });
        try {
          await registerUser(userInfo);
          set({ isLoading: false, error: null });
        } catch (err) {
          const errorMessage = err instanceof Error ? err.message : 'Registration failed. Please try again.';
          set({ error: errorMessage, isLoading: false });
        }
      },
    }),
    {
      name: 'auth-storage', // name of the item in the storage (must be unique)
      partialize: (state) => ({ token: state.token, isAuthenticated: state.isAuthenticated, user: state.user }),
    }
  )
);
