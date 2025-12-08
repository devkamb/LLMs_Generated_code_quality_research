'use client';

import { Code2, Target, Lightbulb, Zap, Shield, Users, ArrowRight, CheckCircle2, Sparkles } from "lucide-react";
import Link from "next/link";
import { getLLMInfo } from "@/lib/llm-info";

export default function AboutPage() {
  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen flex flex-col">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <Link href="/" className="flex items-center gap-3 hover:opacity-80 transition-opacity">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <Code2 className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-white">Migrately</h1>
                <p className="text-sm text-purple-300">Migrate your team's code with ease</p>
              </div>
            </Link>
            <Link
              href="/"
              className="px-6 py-2 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white rounded-lg transition-all duration-200 shadow-lg shadow-purple-500/25"
            >
              Get Started
            </Link>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="container mx-auto px-4 py-16">
        <div className="max-w-4xl mx-auto text-center">
          <div className="inline-flex items-center gap-2 px-4 py-2 bg-purple-500/20 border border-purple-500/30 rounded-full text-purple-300 text-sm font-medium mb-6">
            <Sparkles className="w-4 h-4" />
            Research-Backed AI Code Migration
          </div>
          <h1 className="text-5xl md:text-6xl font-bold text-white mb-6 leading-tight">
            About Migrately
          </h1>
          <p className="text-xl text-white/70 leading-relaxed">
            The first research-backed application for reliable, automated code migration across languages and frameworks.
          </p>
        </div>
      </section>

      {/* Problem Section */}
      <section className="container mx-auto px-4 py-16">
        <div className="max-w-5xl mx-auto">
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-2xl p-8 md:p-12">
            <div className="flex items-center gap-3 mb-6">
              <div className="p-3 bg-red-500/20 rounded-lg">
                <Target className="w-6 h-6 text-red-400" />
              </div>
              <h2 className="text-3xl font-bold text-white">The Problem</h2>
            </div>
            <p className="text-lg text-white/70 leading-relaxed mb-6">
              Currently, there is no research-backed application to reliably migrate code automatically from one language or framework to another while retaining 1-1 identical functionality. AI can get the job done but often:
            </p>
            <ul className="space-y-3 text-white/70">
              <li className="flex items-start gap-3">
                <div className="mt-1 w-2 h-2 rounded-full bg-red-400 flex-shrink-0"></div>
                <span>Hallucinates and introduces bugs or non-existent features</span>
              </li>
              <li className="flex items-start gap-3">
                <div className="mt-1 w-2 h-2 rounded-full bg-red-400 flex-shrink-0"></div>
                <span>Adds more or less than requested, trying to "optimize" based on its own understanding</span>
              </li>
              <li className="flex items-start gap-3">
                <div className="mt-1 w-2 h-2 rounded-full bg-red-400 flex-shrink-0"></div>
                <span>Makes the migration process lengthy and error-prone without proper validation</span>
              </li>
            </ul>
            <p className="text-lg text-white/70 leading-relaxed mt-6">
              The best approach is to migrate each piece slowly, validating that nothing is regressing as the translation happens. However, this process is time-consuming, creating a need for an application that can migrate code easily within an entire repository.
            </p>
          </div>
        </div>
      </section>

      {/* Solution Section */}
      <section className="container mx-auto px-4 py-16">
        <div className="max-w-5xl mx-auto">
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-2xl p-8 md:p-12">
            <div className="flex items-center gap-3 mb-6">
              <div className="p-3 bg-green-500/20 rounded-lg">
                <Lightbulb className="w-6 h-6 text-green-400" />
              </div>
              <h2 className="text-3xl font-bold text-white">Our Solution</h2>
            </div>
            <p className="text-lg text-white/70 leading-relaxed mb-8">
              Migrately is a web application that helps teams migrate their code from the code snippet level up to the repository/codebase level. Fully deployed and available online, our solution is backed by comprehensive research conducted before development began.
            </p>

            <div className="grid md:grid-cols-2 gap-6 mb-8">
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <div className="p-2 bg-purple-500/20 rounded-lg">
                    <Zap className="w-5 h-5 text-purple-400" />
                  </div>
                  <h3 className="text-xl font-semibold text-white">Fine-Tuned Models</h3>
                </div>
                <p className="text-white/70">
                  Every translation uses a fine-tuned model with carefully selected parameters to achieve the highest possible accuracy.
                </p>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <div className="p-2 bg-pink-500/20 rounded-lg">
                    <Shield className="w-5 h-5 text-pink-400" />
                  </div>
                  <h3 className="text-xl font-semibold text-white">Research-Backed</h3>
                </div>
                <p className="text-white/70">
                  Our methods are fully backed by research results, ensuring reliable and accurate code translation.
                </p>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <div className="p-2 bg-blue-500/20 rounded-lg">
                    <Users className="w-5 h-5 text-blue-400" />
                  </div>
                  <h3 className="text-xl font-semibold text-white">Team Collaboration</h3>
                </div>
                <p className="text-white/70">
                  Create organizations and projects to easily organize all your repositories and collaborate with your team.
                </p>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <div className="p-2 bg-green-500/20 rounded-lg">
                    <CheckCircle2 className="w-5 h-5 text-green-400" />
                  </div>
                  <h3 className="text-xl font-semibold text-white">Minimal Effort</h3>
                </div>
                <p className="text-white/70">
                  High-accuracy translations require little to no extra effort on behalf of your team.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Supported Migrations */}
      <section className="container mx-auto px-4 py-16">
        <div className="max-w-5xl mx-auto">
          <div className="text-center mb-12">
            <h2 className="text-4xl font-bold text-white mb-4">Supported Migrations</h2>
            <p className="text-lg text-white/70">
              Currently supporting the most common framework and language migrations
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-6">
            {[
              { from: "PyTorch", to: "JAX", lang: "Python" },
              { from: "Python 2", to: "Python 3", lang: "Python" },
              { from: "Java 8", to: "Java 17", lang: "Java" },
              { from: ".NET 4", to: ".NET 6", lang: "C#" },
              { from: "JavaScript", to: "TypeScript", lang: "JavaScript" },
              { from: "AngularJS", to: "React", lang: "JavaScript" },
            ].map((migration, index) => (
              <div
                key={index}
                className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 hover:bg-white/10 transition-all duration-200"
              >
                <div className="flex items-center justify-between mb-3">
                  <div className="text-white font-semibold">{migration.from}</div>
                  <ArrowRight className="w-5 h-5 text-purple-400" />
                  <div className="text-white font-semibold">{migration.to}</div>
                </div>
                <div className="text-sm text-white/50">{migration.lang}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Technology Stack */}
      <section className="container mx-auto px-4 py-16">
        <div className="max-w-5xl mx-auto">
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-2xl p-8 md:p-12">
            <h2 className="text-3xl font-bold text-white mb-6 text-center">Powered by Advanced AI</h2>
            <p className="text-lg text-white/70 text-center leading-relaxed mb-8">
              Migrately leverages <span className="text-purple-300 font-semibold">{getLLMInfo().name}</span> with custom fine-tuned models to deliver accurate, reliable code translations. Our research-driven approach ensures that every translation maintains functional parity with the original code.
            </p>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="container mx-auto px-4 py-16">
        <div className="max-w-4xl mx-auto">
          <div className="backdrop-blur-sm bg-gradient-to-br from-purple-500/20 to-pink-500/20 border border-purple-500/30 rounded-2xl p-12 text-center">
            <h2 className="text-4xl font-bold text-white mb-4">Ready to migrate your code?</h2>
            <p className="text-lg text-white/80 mb-8">
              Start translating your codebase with confidence using research-backed AI
            </p>
            <Link
              href="/"
              className="inline-flex items-center gap-2 px-8 py-4 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold rounded-lg transition-all duration-200 shadow-lg shadow-purple-500/25"
            >
              Get Started Now
              <ArrowRight className="w-5 h-5" />
            </Link>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="backdrop-blur-sm bg-white/5 border-t border-white/10 py-8 mt-8">
        <div className="container mx-auto px-4">
          <div className="text-center text-sm text-white/60">
            <p className="mb-2">Powered by {getLLMInfo().name}</p>
            <p>Iowa State University COMS 4020</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
