'use client';

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { useToast } from "@/components/Toast";
import { updateUserTier } from "@/lib/api";
import { Code2, ArrowLeft, Check } from "lucide-react";
import Link from "next/link";

export default function Pricing() {
  const router = useRouter();
  const { isAuthenticated, token, user } = useAppStore();
  const toast = useToast();
  const [isUpdating, setIsUpdating] = useState(false);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
    }
  }, [isAuthenticated, router]);

  const handleTierChange = async (newTier: string) => {
    if (!token || !user) return;
    
    if (user.tier === newTier) {
      toast.info(`You're already on the ${newTier} plan`);
      return;
    }

    setIsUpdating(true);
    try {
      const updatedUser = await updateUserTier(token, newTier);
      useAppStore.setState({ user: updatedUser });
      toast.success(`Successfully switched to ${newTier} tier!`);
      
      // Refresh rate limit info
      window.location.reload();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to update tier");
    } finally {
      setIsUpdating(false);
    }
  };

  const tiers = [
    {
      name: "Free",
      icon: "🆓",
      price: "$0",
      period: "forever",
      description: "Perfect for trying out Migrately",
      gradient: "from-gray-500 to-gray-600",
      features: [
        { text: "10 file translations per day", included: true },
        { text: "All framework migrations", included: true },
        { text: "Fine-tuned JAX model", included: true },
        { text: "Translation history", included: true },
        { text: "Folder uploads", included: false },
        { text: "Repository uploads", included: false },
      ],
    },
    {
      name: "Premium",
      icon: "⭐",
      price: "$19",
      period: "per month",
      description: "For teams migrating codebases",
      gradient: "from-purple-500 to-pink-500",
      popular: true,
      features: [
        { text: "Unlimited file translations", included: true },
        { text: "5 folder uploads per day", included: true },
        { text: "All framework migrations", included: true },
        { text: "Fine-tuned JAX model", included: true },
        { text: "Translation history", included: true },
        { text: "Priority support", included: true },
        { text: "Repository uploads", included: false },
      ],
    },
    {
      name: "Pro",
      icon: "💎",
      price: "$49",
      period: "per month",
      description: "For enterprises and large migrations",
      gradient: "from-yellow-500 to-orange-500",
      features: [
        { text: "Unlimited file translations", included: true },
        { text: "Unlimited folder uploads", included: true },
        { text: "3 repository uploads per day", included: true },
        { text: "All framework migrations", included: true },
        { text: "Fine-tuned JAX model", included: true },
        { text: "Translation history", included: true },
        { text: "Priority support", included: true },
        { text: "Advanced analytics", included: true },
      ],
    },
  ];

  if (!isAuthenticated) {
    return null;
  }

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen flex flex-col">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <Link 
              href="/" 
              className="flex items-center gap-2 px-4 py-2 text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
            >
              <ArrowLeft className="w-5 h-5" />
              Back to Editor
            </Link>
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <Code2 className="w-5 h-5 text-white" />
              </div>
              <h1 className="text-2xl font-bold text-white">Pricing Plans</h1>
            </div>
            <div className="w-[140px]" /> {/* Spacer for centering */}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-grow container mx-auto px-4 py-12">
        {/* Intro */}
        <div className="text-center mb-12">
          <h2 className="text-4xl font-bold text-white mb-4">
            Choose Your Migration Plan
          </h2>
          <p className="text-white/60 text-lg max-w-2xl mx-auto">
            Select the perfect plan for your team's code migration needs. Upgrade or downgrade anytime.
          </p>
        </div>

        {/* Pricing Cards */}
        <div className="grid md:grid-cols-3 gap-8 max-w-7xl mx-auto">
          {tiers.map((tier) => (
            <div
              key={tier.name}
              className={`relative backdrop-blur-sm bg-white/5 border ${
                tier.popular ? 'border-purple-500/50 shadow-lg shadow-purple-500/25' : 'border-white/10'
              } rounded-2xl p-8 hover:bg-white/10 transition-all ${
                tier.popular ? 'scale-105' : ''
              }`}
            >
              {tier.popular && (
                <div className="absolute -top-4 left-1/2 transform -translate-x-1/2">
                  <span className="px-4 py-1 bg-gradient-to-r from-purple-500 to-pink-500 text-white text-sm font-bold rounded-full">
                    MOST POPULAR
                  </span>
                </div>
              )}

              {/* Header */}
              <div className="text-center mb-6">
                <div className="text-5xl mb-3">{tier.icon}</div>
                <h3 className="text-2xl font-bold text-white mb-2">{tier.name}</h3>
                <p className="text-white/60 text-sm mb-4">{tier.description}</p>
                <div className="flex items-end justify-center gap-1">
                  <span className="text-5xl font-bold text-white">{tier.price}</span>
                  <span className="text-white/60 text-sm mb-2">/{tier.period}</span>
                </div>
              </div>

              {/* Features */}
              <ul className="space-y-3 mb-8">
                {tier.features.map((feature, index) => (
                  <li key={index} className="flex items-start gap-3">
                    {feature.included ? (
                      <Check className="w-5 h-5 text-green-400 flex-shrink-0 mt-0.5" />
                    ) : (
                      <div className="w-5 h-5 flex-shrink-0 mt-0.5">
                        <div className="w-4 h-4 rounded-full border-2 border-white/20" />
                      </div>
                    )}
                    <span className={`text-sm ${feature.included ? 'text-white' : 'text-white/40'}`}>
                      {feature.text}
                    </span>
                  </li>
                ))}
              </ul>

              {/* CTA Button */}
              <button
                onClick={() => handleTierChange(tier.name.toLowerCase())}
                disabled={isUpdating || user?.tier === tier.name.toLowerCase()}
                className={`w-full px-6 py-3 rounded-lg font-semibold transition-all ${
                  user?.tier === tier.name.toLowerCase()
                    ? 'bg-white/5 text-white/40 cursor-not-allowed'
                    : tier.popular
                    ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white hover:shadow-lg hover:shadow-purple-500/50'
                    : 'bg-white/10 text-white hover:bg-white/20'
                }`}
              >
                {isUpdating ? 'Updating...' : user?.tier === tier.name.toLowerCase() ? 'Current Plan' : `Switch to ${tier.name}`}
              </button>
            </div>
          ))}
        </div>

        {/* FAQ or Additional Info */}
        <div className="mt-16 text-center">
          <p className="text-white/60">
            All plans include access to our fine-tuned JAX translation model and translation history.
          </p>
          <p className="text-white/40 text-sm mt-2">
            * Payment integration coming soon. For now, you can switch tiers from your profile.
          </p>
        </div>
      </main>
    </div>
  );
}
