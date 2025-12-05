'use client';

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { useToast } from "@/components/Toast";
import { detectLanguage } from "@/lib/language-detection";
import { Code2, ArrowRight, Sparkles, FileCode, LogOut, History, User } from "lucide-react";
import Link from "next/link";
import { translateCode, translateBatch, getRateLimitInfo, type TranslateResponse, type BatchTranslationResponse, type RateLimitInfo } from "@/lib/api";
import TranslationResult from "@/components/TranslationResult";
import { getLLMInfo } from "@/lib/llm-info";
import CodeEditor from "@/components/CodeEditor";
import FileUploadButton from "@/components/FileUploadButton";
import FileTreeView, { FileNode } from "@/components/FileTreeView";
import { Badge } from "@/components/ui/badge";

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
  const [uploadMode, setUploadMode] = useState<'text' | 'file' | 'folder'>('text');
  const [uploadedFiles, setUploadedFiles] = useState<FileNode[]>([]);
  const [batchResults, setBatchResults] = useState<BatchTranslationResponse | null>(null);
  const [expandedResults, setExpandedResults] = useState<Set<number>>(new Set());
  const [rateLimitInfo, setRateLimitInfo] = useState<RateLimitInfo | null>(null);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
    }
  }, [isAuthenticated, router]);

  useEffect(() => {
    if (isAuthenticated && token) {
      getRateLimitInfo(token)
        .then(setRateLimitInfo)
        .catch(console.error);
    }
  }, [isAuthenticated, token]);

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
    setBatchResults(null);
    setSourceCode("");
    setUploadedFiles([]);
    setExpandedResults(new Set());
  };

  const toggleResultExpansion = (index: number) => {
    setExpandedResults(prev => {
      const newSet = new Set(prev);
      if (newSet.has(index)) {
        newSet.delete(index);
      } else {
        newSet.add(index);
      }
      return newSet;
    });
  };

  // File upload handlers
  const processFiles = (files: File[]): FileNode[] => {
    const validPythonExtensions = ['.py', '.pyx', '.pyw', '.pyi'];
    
    return files
      .filter(file => {
        const fileName = file.name.toLowerCase();
        
        // Skip hidden/system files
        if (fileName.startsWith('.') || fileName.startsWith('__')) {
          console.log(`Skipping system file: ${file.name}`);
          return false;
        }
        
        // Check if it's a Python file
        const isPythonFile = validPythonExtensions.some(ext => fileName.endsWith(ext));
        if (!isPythonFile) {
          toast.warning(`${file.name} skipped - only Python files (.py) are supported`);
          return false;
        }
        
        // Validate file size (1MB limit)
        if (file.size > 1024 * 1024) {
          toast.error(`${file.name} exceeds 1MB limit`);
          return false;
        }
        
        // Skip empty files
        if (file.size === 0) {
          toast.warning(`${file.name} skipped - file is empty`);
          return false;
        }
        
        return true;
      })
      .map(file => ({
        name: file.name,
        path: file.webkitRelativePath || file.name,
        size: file.size,
        type: file.type || 'text/plain',
        selected: true,
        isDirectory: false,
        file: file,
      }));
  };

  const buildFileTree = (flatFiles: FileNode[]): FileNode[] => {
    const root: FileNode[] = [];
    const map = new Map<string, FileNode>();

    flatFiles.forEach(file => {
      const parts = file.path.split('/');
      let currentPath = '';

      parts.forEach((part, index) => {
        const parentPath = currentPath;
        currentPath = currentPath ? `${currentPath}/${part}` : part;

        if (!map.has(currentPath)) {
          const isLastPart = index === parts.length - 1;
          const node: FileNode = isLastPart
            ? file
            : {
                name: part,
                path: currentPath,
                size: 0,
                type: 'folder',
                selected: false,
                isDirectory: true,
                children: [],
              };

          map.set(currentPath, node);

          if (parentPath) {
            const parent = map.get(parentPath);
            if (parent && parent.children && !parent.children.includes(node)) {
              parent.children.push(node);
            }
          } else {
            if (!root.includes(node)) {
              root.push(node);
            }
          }
        }
      });
    });

    return root;
  };

  const handleFilesSelected = (files: File[]) => {
    console.log('Raw files received:', files.length, files);
    const processedFiles = processFiles(files);
    console.log('Processed files:', processedFiles);
    
    if (processedFiles.length === 0) {
      toast.error('No valid Python files found. Please upload .py files only.');
      return;
    }
    
    const tree = buildFileTree(processedFiles);
    console.log('Built tree:', tree);
    setUploadedFiles(tree);
    toast.success(`${processedFiles.length} Python file(s) ready for translation`);
  };

  const handleSelectionChange = (path: string, selected: boolean) => {
    const updateSelection = (nodes: FileNode[]): FileNode[] => {
      return nodes.map(node => {
        if (node.path === path) {
          return { ...node, selected };
        }
        if (node.children) {
          return { ...node, children: updateSelection(node.children) };
        }
        return node;
      });
    };
    setUploadedFiles(updateSelection(uploadedFiles));
  };

  const handleSelectAll = () => {
    const selectAll = (nodes: FileNode[]): FileNode[] => {
      return nodes.map(node => ({
        ...node,
        selected: !node.isDirectory,
        children: node.children ? selectAll(node.children) : undefined,
      }));
    };
    setUploadedFiles(selectAll(uploadedFiles));
  };

  const handleDeselectAll = () => {
    const deselectAll = (nodes: FileNode[]): FileNode[] => {
      return nodes.map(node => ({
        ...node,
        selected: false,
        children: node.children ? deselectAll(node.children) : undefined,
      }));
    };
    setUploadedFiles(deselectAll(uploadedFiles));
  };
  const handleClearAll = () => {
    setUploadedFiles([]);
    toast.success('All files cleared');
  };

  // Get count of selected files
  const getSelectedFilesCount = (): number => {
    const countSelected = (nodes: FileNode[]): number => {
      return nodes.reduce((count, node) => {
        if (node.selected && !node.isDirectory) {
          return count + 1;
        }
        if (node.children) {
          return count + countSelected(node.children);
        }
        return count;
      }, 0);
    };
    return countSelected(uploadedFiles);
  };

  // Get selected files for translation
  const getSelectedFiles = (): FileNode[] => {
    const selected: FileNode[] = [];
    const collectSelected = (nodes: FileNode[]) => {
      nodes.forEach(node => {
        if (node.selected && !node.isDirectory && node.file) {
          selected.push(node);
        }
        if (node.children) {
          collectSelected(node.children);
        }
      });
    };
    collectSelected(uploadedFiles);
    return selected;
  };

  // Handle batch translation
  const handleBatchTranslate = async () => {
    const selectedFiles = getSelectedFiles();
    
    if (selectedFiles.length === 0) {
      toast.warning("Please select at least one file to translate");
      return;
    }

    if (!token) {
      toast.error("Please log in to translate code");
      router.push("/login");
      return;
    }

    setIsLoading(true);
    setBatchResults(null);
    setLastError(null);

    try {
      // Read file contents
      const fileItems = await Promise.all(
        selectedFiles.map(async (node) => {
          const content = await node.file!.text();
          return {
            filename: node.name,
            content: content,
            path: node.path,
          };
        })
      );

      // Call batch translation API
      const result = await translateBatch(
        {
          files: fileItems,
          target_framework: targetLang,
          source_framework: detectedLang,
        },
        token
      );

      setBatchResults(result);
      setLastError(null);
      toast.success(`Translation completed! ${result.successful} succeeded, ${result.failed} failed`);
    } catch (error) {
      console.error("Batch translation error:", error);
      const errorMessage = error instanceof Error ? error.message : "Batch translation failed. Please try again.";
      setLastError(errorMessage);
      toast.error(errorMessage);
    } finally {
      setIsLoading(false);
    }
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
              {rateLimitInfo && (
                <div className="flex flex-col items-end gap-1 mr-4 px-4 py-2 bg-white/5 rounded-lg">
                  <Badge variant={rateLimitInfo.tier === "pro" ? "default" : rateLimitInfo.tier === "premium" ? "default" : "secondary"}>
                    {rateLimitInfo.tier.toUpperCase()}
                  </Badge>
                  <div className="flex flex-col text-xs text-purple-300">
                    <span>Files: {rateLimitInfo.file.remaining === null ? "∞" : `${rateLimitInfo.file.remaining}/${rateLimitInfo.file.limit}`}</span>
                    {rateLimitInfo.folder.enabled && (
                      <span>Folders: {rateLimitInfo.folder.remaining === null ? "∞" : `${rateLimitInfo.folder.remaining}/${rateLimitInfo.folder.limit}`}</span>
                    )}
                    {rateLimitInfo.repo.enabled && (
                      <span>Repos: {rateLimitInfo.repo.remaining === null ? "∞" : `${rateLimitInfo.repo.remaining}/${rateLimitInfo.repo.limit}`}</span>
                    )}
                  </div>
                </div>
              )}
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
        {!translationResult && !batchResults ? (
          <>
            {/* Upload Mode Selector */}
            <div className="flex gap-3 mb-6">
              <button
                onClick={() => setUploadMode('text')}
                className={`px-6 py-3 rounded-lg font-medium transition-all duration-200 ${
                  uploadMode === 'text'
                    ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white shadow-lg shadow-purple-500/25'
                    : 'bg-white/5 text-white/60 hover:bg-white/10 hover:text-white'
                }`}
              >
                📝 Paste Code
              </button>
              <button
                onClick={() => setUploadMode('file')}
                disabled={!rateLimitInfo?.folder.enabled}
                className={`px-6 py-3 rounded-lg font-medium transition-all duration-200 ${
                  uploadMode === 'file'
                    ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white shadow-lg shadow-purple-500/25'
                    : !rateLimitInfo?.folder.enabled
                    ? 'bg-white/5 text-white/30 cursor-not-allowed'
                    : 'bg-white/5 text-white/60 hover:bg-white/10 hover:text-white'
                }`}
                title={!rateLimitInfo?.folder.enabled ? 'Upgrade to Premium to upload files' : ''}
              >
                📄 Upload Files {!rateLimitInfo?.folder.enabled && '🔒'}
              </button>
              <button
                onClick={() => setUploadMode('folder')}
                disabled={!rateLimitInfo?.folder.enabled}
                className={`px-6 py-3 rounded-lg font-medium transition-all duration-200 ${
                  uploadMode === 'folder'
                    ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white shadow-lg shadow-purple-500/25'
                    : !rateLimitInfo?.folder.enabled
                    ? 'bg-white/5 text-white/30 cursor-not-allowed'
                    : 'bg-white/5 text-white/60 hover:bg-white/10 hover:text-white'
                }`}
                title={!rateLimitInfo?.folder.enabled ? 'Upgrade to Premium to upload folders' : ''}
              >
                📁 Upload Folder {!rateLimitInfo?.folder.enabled && '🔒'}
              </button>
            </div>

            {/* Translation Form */}
            {uploadMode === 'text' && (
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
            )}

            {/* File Upload Mode */}
            {(uploadMode === 'file' || uploadMode === 'folder') && (
              <div className="space-y-6">
                <FileUploadButton
                  onFilesSelected={handleFilesSelected}
                  multiple={true}
                  isFolder={uploadMode === 'folder'}
                />
                {uploadedFiles.length > 0 && (
                  <>
                    <FileTreeView
                      files={uploadedFiles}
                      onSelectionChange={handleSelectionChange}
                      onSelectAll={handleSelectAll}
                      onDeselectAll={handleDeselectAll}
                      onClearAll={handleClearAll}
                    />
                    
                    {/* Target Framework Selection */}
                    <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                      <label htmlFor="batch-target-lang" className="block text-white/80 font-medium mb-3">
                        Target Framework
                      </label>
                      <select
                        id="batch-target-lang"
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

                    {/* Translate Button */}
                    <button
                      className="w-full bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-4 px-8 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2 transition-all duration-200 shadow-lg shadow-purple-500/25"
                      onClick={handleBatchTranslate}
                      disabled={isLoading || getSelectedFilesCount() === 0}
                    >
                      {isLoading ? (
                        <>
                          <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                          </svg>
                          <span>Translating {getSelectedFilesCount()} file(s)...</span>
                        </>
                      ) : (
                        <>
                          <span>Translate {getSelectedFilesCount()} Selected File(s)</span>
                          <ArrowRight className="w-5 h-5" />
                        </>
                      )}
                    </button>
                  </>
                )}
              </div>
            )}
          </>
        ) : translationResult ? (
          <>
            {/* Single Translation Results */}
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
        ) : batchResults ? (
          <>
            {/* Batch Translation Results */}
            <div className="mb-6 flex items-center justify-between">
              <h2 className="text-2xl font-bold text-white">Batch Translation Results</h2>
              <button
                onClick={handleNewTranslation}
                className="px-6 py-2 backdrop-blur-sm bg-white/10 hover:bg-white/20 border border-white/20 text-white rounded-lg transition-all duration-200"
              >
                New Translation
              </button>
            </div>

            {/* Summary */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 mb-6">
              <div className="grid grid-cols-3 gap-4 text-center">
                <div>
                  <div className="text-3xl font-bold text-white">{batchResults.total_files}</div>
                  <div className="text-sm text-white/60">Total Files</div>
                </div>
                <div>
                  <div className="text-3xl font-bold text-green-400">{batchResults.successful}</div>
                  <div className="text-sm text-white/60">Successful</div>
                </div>
                <div>
                  <div className="text-3xl font-bold text-red-400">{batchResults.failed}</div>
                  <div className="text-sm text-white/60">Failed</div>
                </div>
              </div>
            </div>

            {/* Individual File Results */}
            <div className="space-y-3">
              {batchResults.results.map((result, index) => {
                const isExpanded = expandedResults.has(index);
                return (
                  <div
                    key={index}
                    className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl overflow-hidden"
                  >
                    <button
                      onClick={() => toggleResultExpansion(index)}
                      className={`w-full p-4 text-left transition-colors ${
                        result.success ? 'bg-green-500/10 hover:bg-green-500/15' : 'bg-red-500/10 hover:bg-red-500/15'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-3 flex-1">
                          <div className={`w-8 h-8 rounded-full flex items-center justify-center ${
                            result.success ? 'bg-green-500/20 text-green-400' : 'bg-red-500/20 text-red-400'
                          }`}>
                            {result.success ? '✓' : '✗'}
                          </div>
                          <div className="flex-1">
                            <div className="font-semibold text-white">{result.filename}</div>
                            <div className="text-sm text-white/60">{result.path}</div>
                          </div>
                        </div>
                        <div className="flex items-center gap-3">
                          {result.success && (
                            <div className="text-xs text-white/50">
                              {result.model}
                            </div>
                          )}
                          <div className={`text-white/60 transition-transform ${isExpanded ? 'rotate-180' : ''}`}>
                            ▼
                          </div>
                        </div>
                      </div>
                      {result.error_message && !isExpanded && (
                        <div className="mt-2 text-sm text-red-300">
                          ⚠️ {result.error_message}
                        </div>
                      )}
                    </button>
                    {isExpanded && (
                      <div className="p-4 border-t border-white/10">
                        {result.error_message ? (
                          <div className="p-3 bg-red-500/20 border border-red-500/30 rounded-lg">
                            <p className="text-sm text-red-200">⚠️ {result.error_message}</p>
                          </div>
                        ) : (
                          <div className="grid grid-cols-2 gap-4">
                            <div>
                              <div className="text-sm text-white/60 mb-2">Original</div>
                              <pre className="bg-black/40 p-4 rounded-lg overflow-x-auto text-sm text-white/80 max-h-96 overflow-y-auto">
                                <code>{result.original_content}</code>
                              </pre>
                            </div>
                            <div>
                              <div className="text-sm text-white/60 mb-2">Translated ({targetLang})</div>
                              <pre className="bg-black/40 p-4 rounded-lg overflow-x-auto text-sm text-white/80 max-h-96 overflow-y-auto">
                                <code>{result.translated_content}</code>
                              </pre>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        ) : null}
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
