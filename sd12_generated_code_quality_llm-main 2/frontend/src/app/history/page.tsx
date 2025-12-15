'use client';

import { useState, useEffect, useCallback } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { getTranslationHistory, deleteTranslation, deleteAllTranslations, getBatchDetails, type Translation } from "@/lib/api";
import ConfirmDialog from "@/components/ConfirmDialog";
import { useToast } from "@/components/Toast";
import { Code2, ArrowLeft, Calendar, Clock, CheckCircle2, XCircle, Loader2, Search, Filter, Trash2 } from "lucide-react";
import Link from "next/link";
import { getLLMInfo } from "@/lib/llm-info";
import CodeBlock from "@/components/CodeBlock";

export default function HistoryPage() {
  const router = useRouter();
  const { isAuthenticated, token } = useAppStore();
  const toast = useToast();
  
  const [translations, setTranslations] = useState<Translation[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [currentPage, setCurrentPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [deleteAllConfirmOpen, setDeleteAllConfirmOpen] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);
  const [expandedBatches, setExpandedBatches] = useState<Set<string>>(new Set());
  const [batchDetails, setBatchDetails] = useState<Record<string, any>>({});

  const loadHistory = useCallback(async () => {
    if (!token) return;
    
    setIsLoading(true);
    try {
      const data = await getTranslationHistory(token, currentPage, 10);
      setTranslations(data.translations);
      setTotalPages(Math.ceil(data.total / data.per_page));
    } catch (error) {
      toast.error("Failed to load translation history");
      console.error(error);
    } finally {
      setIsLoading(false);
    }
  }, [token, currentPage, toast]);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
      return;
    }

    loadHistory();
  }, [isAuthenticated, router, loadHistory]);

  const filteredTranslations = translations.filter((translation) => {
    const matchesSearch = searchQuery === "" || 
      translation.source_lang?.toLowerCase().includes(searchQuery.toLowerCase()) ||
      translation.target_lang.toLowerCase().includes(searchQuery.toLowerCase());
    
    const matchesStatus = statusFilter === "all" || translation.status === statusFilter;
    
    return matchesSearch && matchesStatus;
  });

  const handleViewDetails = (translation: Translation) => {
    // Store the translation data in localStorage for the results page
    const viewData = {
      sourceCode: translation.source_code,
      translationResult: {
        translated: translation.translated_code || "",
        detected_lang: translation.source_lang || "Unknown",
        target_lang: translation.target_lang,
        model: translation.model_used || "Unknown",
        prompt: "",
        params: {},
        run_id: translation.run_id || "",
        duration_ms: translation.duration_ms || 0,
      }
    };
    localStorage.setItem("viewTranslation", JSON.stringify(viewData));
    router.push("/results");
  };

  const handleDeleteClick = (e: React.MouseEvent, translationId: string) => {
    e.stopPropagation(); // Prevent navigation to details
    setDeletingId(translationId);
    setDeleteConfirmOpen(true);
  };

  const handleDeleteConfirm = async () => {
    if (!token || !deletingId) return;

    setIsDeleting(true);
    try {
      await deleteTranslation(token, deletingId);
      toast.success("Translation deleted successfully");
      setDeleteConfirmOpen(false);
      setDeletingId(null);
      // Reload the current page
      await loadHistory();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to delete translation");
    } finally {
      setIsDeleting(false);
    }
  };

  const handleClearAllClick = () => {
    setDeleteAllConfirmOpen(true);
  };

  const handleClearAllConfirm = async () => {
    if (!token) return;

    setIsDeleting(true);
    try {
      await deleteAllTranslations(token);
      toast.success("All translations cleared successfully");
      setDeleteAllConfirmOpen(false);
      // Reload history
      await loadHistory();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to clear translations");
    } finally {
      setIsDeleting(false);
    }
  };

  const toggleBatchExpansion = async (batchId: string) => {
    if (!token) return;

    const newExpanded = new Set(expandedBatches);
    if (newExpanded.has(batchId)) {
      newExpanded.delete(batchId);
    } else {
      newExpanded.add(batchId);
      // Load batch details if not already loaded
      if (!batchDetails[batchId]) {
        try {
          const details = await getBatchDetails(token, batchId);
          setBatchDetails(prev => ({ ...prev, [batchId]: details }));
        } catch (error) {
          toast.error("Failed to load batch details");
        }
      }
    }
    setExpandedBatches(newExpanded);
  };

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
              <h1 className="text-2xl font-bold text-white">Translation History</h1>
            </div>
            <div className="w-[140px]" /> {/* Spacer for centering */}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-grow container mx-auto px-4 py-8">
        {/* Actions Bar */}
        {translations.length > 0 && (
          <div className="flex justify-end mb-4">
            <button
              onClick={handleClearAllClick}
              className="flex items-center gap-2 px-4 py-2 bg-red-500/20 hover:bg-red-500/30 border border-red-500/30 text-red-300 rounded-lg transition-all"
            >
              <Trash2 className="w-4 h-4" />
              Clear All History
            </button>
          </div>
        )}

        {/* Filters */}
        <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 mb-6">
          <div className="flex flex-col md:flex-row gap-4">
            {/* Search */}
            <div className="flex-1 relative">
              <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-white/40" />
              <input
                type="text"
                placeholder="Search by language..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full pl-10 pr-4 py-3 bg-white/10 border border-white/20 text-white placeholder:text-white/40 rounded-lg focus:outline-none focus:ring-2 focus:ring-purple-500"
              />
            </div>

            {/* Status Filter */}
            <div className="relative">
              <Filter className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-white/40" />
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                className="pl-10 pr-8 py-3 bg-white/10 border border-white/20 text-white rounded-lg focus:outline-none focus:ring-2 focus:ring-purple-500 appearance-none cursor-pointer"
              >
                <option value="all" className="bg-slate-800">All Status</option>
                <option value="completed" className="bg-slate-800">Completed</option>
                <option value="error" className="bg-slate-800">Error</option>
                <option value="pending" className="bg-slate-800">Pending</option>
              </select>
            </div>
          </div>
        </div>

        {/* Translations List */}
        {isLoading ? (
          <div className="flex items-center justify-center py-20">
            <Loader2 className="w-12 h-12 text-purple-400 animate-spin" />
          </div>
        ) : filteredTranslations.length === 0 ? (
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-12 text-center">
            <Code2 className="w-16 h-16 text-white/40 mx-auto mb-4" />
            <h2 className="text-2xl font-bold text-white mb-2">No Translations Found</h2>
            <p className="text-white/60 mb-6">
              {searchQuery || statusFilter !== "all" 
                ? "Try adjusting your filters" 
                : "Start translating code to see your history here"}
            </p>
            <Link
              href="/"
              className="inline-block px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold rounded-lg transition-all duration-200"
            >
              Translate Code
            </Link>
          </div>
        ) : (
          <div className="space-y-4">
            {filteredTranslations.map((translation) => {
              // Only treat as batch if it has a valid batch_id (new batches)
              // Old translations with just batch flag in params will show as single items
              const isBatch = translation.batch_id !== null && translation.batch_id !== undefined && translation.batch_id !== '';
              const isExpanded = isBatch && expandedBatches.has(translation.batch_id!);
              const batch = isBatch && translation.batch_id ? batchDetails[translation.batch_id] : null;
              
              return (
              <div 
                key={translation.id}
                className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 hover:bg-white/10 transition-all relative group"
              >
                {/* Delete Button */}
                <button
                  onClick={(e) => handleDeleteClick(e, translation.id)}
                  className="absolute top-4 right-4 p-2 bg-red-500/20 hover:bg-red-500/30 border border-red-500/30 text-red-300 rounded-lg opacity-0 group-hover:opacity-100 transition-all z-10"
                  title="Delete translation"
                >
                  <Trash2 className="w-4 h-4" />
                </button>

                {/* Batch Entry */}
                {isBatch ? (
                  <button
                    onClick={() => toggleBatchExpansion(translation.batch_id!)}
                    className="w-full text-left"
                  >
                    <div className="flex items-start justify-between pr-12">
                      <div className="flex items-center gap-3 flex-1">
                        <div className="p-2 rounded-lg bg-blue-500/20">
                          <CheckCircle2 className="w-5 h-5 text-blue-400" />
                        </div>
                        <div className="flex-1">
                          <div className="flex items-center gap-2 mb-1 flex-wrap">
                            <span className="px-2 py-1 bg-purple-500/20 text-purple-300 rounded text-sm font-medium">
                              {translation.source_lang || "Unknown"}
                            </span>
                            <ArrowLeft className="w-4 h-4 text-white/40 rotate-180" />
                            <span className="px-2 py-1 bg-pink-500/20 text-pink-300 rounded text-sm font-medium">
                              {translation.target_lang}
                            </span>
                            <span className={`px-2 py-1 rounded text-xs font-medium ${
                              translation.params?.repo_url 
                                ? 'bg-yellow-500/20 text-yellow-300' 
                                : 'bg-blue-500/20 text-blue-300'
                            }`}>
                              {translation.params?.repo_url ? '📦 Repository' : '📁 Batch'} {batch ? `(${batch.total_files} files)` : ''}
                            </span>
                          </div>
                          <p className="text-white/60 text-sm">
                            {batch ? `${batch.successful} successful, ${batch.failed} failed` : 'Click to load files'}
                          </p>
                          {translation.params?.repo_url && (
                            <p className="text-white/40 text-xs mt-1 font-mono">
                              {translation.params.repo_url}
                            </p>
                          )}
                        </div>
                        <div className={`text-white/60 transition-transform ${isExpanded ? 'rotate-180' : ''}`}>
                          ▼
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="flex items-center gap-2 text-white/60 text-sm mb-1">
                          <Calendar className="w-4 h-4" />
                          {new Date(translation.created_at).toLocaleDateString()}
                        </div>
                      </div>
                    </div>
                    
                    {/* Expanded Batch Files */}
                    {isExpanded && batch && (
                      <div className="mt-4 pl-12 space-y-2 border-l-2 border-white/10">
                        {batch.translations.map((file: Translation) => (
                          <button
                            key={file.id}
                            onClick={(e) => {
                              e.stopPropagation();
                              handleViewDetails(file);
                            }}
                            className="w-full p-3 bg-white/5 hover:bg-white/10 rounded-lg transition-colors text-left"
                          >
                            <div className="flex items-center gap-2 mb-2">
                              <div className={`w-4 h-4 rounded-full flex items-center justify-center ${
                                file.status === 'completed' ? 'bg-green-500/20 text-green-400' : 'bg-red-500/20 text-red-400'
                              }`}>
                                {file.status === 'completed' ? '✓' : '✗'}
                              </div>
                              <span className="text-white text-sm font-medium">
                                {file.params?.filename || 'Unknown file'}
                              </span>
                              <span className="text-white/40 text-xs ml-auto">Click to view code →</span>
                            </div>
                            {file.error_message && (
                              <p className="text-red-300 text-xs ml-6">{file.error_message}</p>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                  </button>
                ) : (
                  /* Single Translation */
                  <div 
                    onClick={() => handleViewDetails(translation)}
                    className="cursor-pointer"
                  >
                    <div className="flex items-start justify-between pr-12">
                      <div className="flex items-center gap-3">
                        <div className={`p-2 rounded-lg ${
                          translation.status === 'completed' 
                            ? 'bg-green-500/20' 
                            : translation.status === 'error'
                            ? 'bg-red-500/20'
                            : 'bg-yellow-500/20'
                        }`}>
                          {translation.status === 'completed' ? (
                            <CheckCircle2 className="w-5 h-5 text-green-400" />
                          ) : translation.status === 'error' ? (
                            <XCircle className="w-5 h-5 text-red-400" />
                          ) : (
                            <Loader2 className="w-5 h-5 text-yellow-400" />
                          )}
                        </div>
                        <div>
                          <div className="flex items-center gap-2 mb-1">
                            <span className="px-2 py-1 bg-purple-500/20 text-purple-300 rounded text-sm font-medium">
                              {translation.source_lang || "Unknown"}
                            </span>
                            <ArrowLeft className="w-4 h-4 text-white/40 rotate-180" />
                            <span className="px-2 py-1 bg-pink-500/20 text-pink-300 rounded text-sm font-medium">
                              {translation.target_lang}
                            </span>
                          </div>
                          <p className="text-white/60 text-sm">
                            {translation.model_used || "Unknown Model"}
                          </p>
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="flex items-center gap-2 text-white/60 text-sm mb-1">
                          <Calendar className="w-4 h-4" />
                          {new Date(translation.created_at).toLocaleDateString()}
                        </div>
                        {translation.duration_ms && (
                          <div className="flex items-center gap-2 text-white/60 text-sm">
                            <Clock className="w-4 h-4" />
                            {translation.duration_ms}ms
                          </div>
                        )}
                      </div>
                    </div>
                    <div className="overflow-hidden mt-4" style={{ maxHeight: '120px' }}>
                      <CodeBlock 
                        code={translation.source_code} 
                        language={translation.source_lang || "python"}
                        showLineNumbers={false}
                        maxHeight="120px"
                        className="border border-white/10"
                      />
                    </div>
                  </div>
                )}
              </div>
              );
            })}
          </div>
        )}

        {/* Pagination */}
        {totalPages > 1 && (
          <div className="flex items-center justify-center gap-2 mt-8">
            <button
              onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
              disabled={currentPage === 1}
              className="px-4 py-2 bg-white/10 hover:bg-white/20 disabled:opacity-50 disabled:cursor-not-allowed text-white rounded-lg transition-all"
            >
              Previous
            </button>
            <span className="px-4 py-2 text-white">
              Page {currentPage} of {totalPages}
            </span>
            <button
              onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))}
              disabled={currentPage === totalPages}
              className="px-4 py-2 bg-white/10 hover:bg-white/20 disabled:opacity-50 disabled:cursor-not-allowed text-white rounded-lg transition-all"
            >
              Next
            </button>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="backdrop-blur-sm bg-white/5 border-t border-white/10 py-4 mt-8">
        <div className="container mx-auto px-4 text-center text-sm text-white/60">
          <p>Powered by {getLLMInfo().name} • Iowa State University COMS 4020</p>
        </div>
      </footer>

      {/* Delete Confirmation Dialog */}
      <ConfirmDialog
        isOpen={deleteConfirmOpen}
        onClose={() => {
          setDeleteConfirmOpen(false);
          setDeletingId(null);
        }}
        onConfirm={handleDeleteConfirm}
        title={deletingId && translations.find(t => t.id === deletingId)?.batch_id ? "Delete Batch" : "Delete Translation"}
        message={deletingId && translations.find(t => t.id === deletingId)?.batch_id ? "Are you sure you want to delete this entire batch? All files in this batch will be deleted. This action cannot be undone." : "Are you sure you want to delete this translation? This action cannot be undone."}
        confirmText="Delete"
        cancelText="Cancel"
        isDestructive={true}
        isLoading={isDeleting}
      />

      {/* Clear All Confirmation Dialog */}
      <ConfirmDialog
        isOpen={deleteAllConfirmOpen}
        onClose={() => setDeleteAllConfirmOpen(false)}
        onConfirm={handleClearAllConfirm}
        title="Clear All History"
        message="Are you sure you want to delete ALL translations? This will permanently remove all your translation history and cannot be undone."
        confirmText="Clear All"
        cancelText="Cancel"
        isDestructive={true}
        isLoading={isDeleting}
      />
    </div>
  );
}
