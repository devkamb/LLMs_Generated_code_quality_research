"use client";

import { useState, useEffect, Suspense } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import Link from "next/link";
import { useToast } from "@/components/Toast";
import { verifyResetPin } from "@/lib/api";
import { Shield, ArrowLeft } from "lucide-react";

function VerifyPinForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const toast = useToast();
  const [email, setEmail] = useState("");
  const [pin, setPin] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    const emailParam = searchParams.get("email");
    if (emailParam) {
      setEmail(emailParam);
    } else {
      // If no email in URL, redirect back to forgot password
      router.push("/forgot-password");
    }
  }, [searchParams, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();

    if (!email || !pin) {
      toast.warning("Please enter the PIN code");
      return;
    }

    if (pin.length !== 6) {
      toast.warning("PIN must be 6 digits");
      return;
    }

    setIsLoading(true);
    try {
      const response = await verifyResetPin(email, pin);
      toast.success("PIN verified! Enter your new password");
      // Navigate to reset password page with reset_token
      router.push(`/reset-password?token=${response.reset_token}`);
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Invalid or expired PIN");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-4">
      <div className="w-full max-w-md">
        {/* Logo and Title */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center justify-center p-3 bg-gradient-to-br from-purple-500 to-pink-500 rounded-2xl mb-4">
            <Shield className="w-8 h-8 text-white" />
          </div>
          <h1 className="text-4xl font-bold text-white mb-2">Enter PIN Code</h1>
          <p className="text-purple-300">
            We sent a 6-digit code to <span className="font-semibold text-white">{email}</span>
          </p>
          <p className="text-sm text-purple-400 mt-2">
            Check your terminal/console for the PIN
          </p>
        </div>

        {/* PIN Verification Form */}
        <div className="backdrop-blur-sm bg-white/10 border border-white/20 rounded-2xl p-8 shadow-2xl">
          <form className="space-y-6" onSubmit={handleSubmit}>
            <div className="space-y-2">
              <label htmlFor="pin" className="text-sm font-medium text-white">
                PIN Code
              </label>
              <Input
                id="pin"
                type="text"
                placeholder="Enter 6-digit PIN"
                value={pin}
                onChange={(e) => {
                  // Only allow numbers and limit to 6 digits
                  const value = e.target.value.replace(/\D/g, "").slice(0, 6);
                  setPin(value);
                }}
                className="text-center text-2xl font-mono tracking-widest bg-white/5 border-white/20 text-white placeholder:text-white/40 focus:border-purple-500 focus:ring-purple-500"
                maxLength={6}
                required
              />
              <p className="text-xs text-purple-300 text-center">
                PIN expires in 15 minutes
              </p>
            </div>

            <Button
              type="submit"
              className="w-full bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-3 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed transition-all duration-200 shadow-lg shadow-purple-500/25 hover:shadow-purple-500/40"
              disabled={isLoading || pin.length !== 6}
            >
              {isLoading ? (
                <span className="flex items-center justify-center gap-2">
                  <svg className="animate-spin h-5 w-5" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  Verifying...
                </span>
              ) : (
                "Verify PIN"
              )}
            </Button>
          </form>

          <div className="mt-6 text-center space-y-2">
            <button
              onClick={() => router.push(`/forgot-password`)}
              className="text-sm text-purple-300 hover:text-purple-200 transition-colors"
            >
              Didn&apos;t receive a code? Send again
            </button>
            <div>
              <Link href="/login" className="flex items-center justify-center gap-2 text-sm text-purple-300 hover:text-purple-200 font-semibold transition-colors">
                <ArrowLeft className="w-4 h-4" />
                Back to Login
              </Link>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="mt-8 text-center text-sm text-white/40">
          <p>Iowa State University COMS 4020</p>
        </div>
      </div>
    </div>
  );
}

export default function VerifyPinPage() {
  return (
    <Suspense fallback={
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="text-white">Loading...</div>
      </div>
    }>
      <VerifyPinForm />
    </Suspense>
  );
}
