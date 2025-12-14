'use client';

import { useEffect, useState, Suspense } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import Link from "next/link"; 
import { useAppStore } from "@/store/store";
import { useToast } from "@/components/Toast";
import { Code2, ArrowRight, Sparkles, FileCode, LogOut, History, User, DollarSign, Building2, FolderOpen } from "lucide-react";import { translateCode, translateBatch, translateRepo, getRateLimitInfo, createTranslationRecord, sendTranslationEmail, type TranslateResponse, type BatchTranslationResponse, type RepoTranslationResponse, type RateLimitInfo } from "@/lib/api";
import TranslationResult from "@/components/TranslationResult";
import { getLLMInfo } from "@/lib/llm-info";
import CodeEditor from "@/components/CodeEditor";
import { detectLanguage } from "@/lib/language-detection";
import FileUploadButton from "@/components/FileUploadButton";
import FileTreeView, { FileNode } from "@/components/FileTreeView";
import { Badge } from "@/components/ui/badge";

interface ProjectContext {
  projectId: string;
  orgId: string;
  projectName?: string;
  defaultSourceLang?: string;
  defaultTargetLang?: string;
}

function HomeContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { isAuthenticated, logout, token } = useAppStore();
  const toast = useToast();
  const [sourceCode, setSourceCode] = useState("");
  const [sourceLang, setSourceLang] = useState("pytorch");
  const [isLoading, setIsLoading] = useState(false);
  const [translationResult, setTranslationResult] = useState<TranslateResponse | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);
  const [uploadMode, setUploadMode] = useState<'text' | 'file' | 'folder' | 'repo'>('text');
  const [uploadedFiles, setUploadedFiles] = useState<FileNode[]>([]);
  const [batchResults, setBatchResults] = useState<BatchTranslationResponse | null>(null);
  const [expandedResults, setExpandedResults] = useState<Set<number>>(new Set());
  const [rateLimitInfo, setRateLimitInfo] = useState<RateLimitInfo | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [repoUrl, setRepoUrl] = useState<string>('');

  // Project context state
  const [projectContext, setProjectContext] = useState<ProjectContext | null>(null);

  // Auto-detect framework when code is pasted
  useEffect(() => {
    if (sourceCode && uploadMode === 'text') {
      const detectedFramework = detectLanguage(sourceCode);
      if (detectedFramework !== '—' && detectedFramework !== sourceLang) {
        // Only auto-switch if we're confident about the detection
        setSourceLang(detectedFramework);
        setValidationError(null);
      }
    }
  }, [sourceCode, uploadMode]);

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

  // Load project context from URL or sessionStorage
  useEffect(() => {
    const projectIdFromUrl = searchParams.get('project');
    
    if (projectIdFromUrl) {
      // Try to get full context from sessionStorage
      const storedContext = sessionStorage.getItem('translationContext');
      if (storedContext) {
        try {
          const context = JSON.parse(storedContext);
          if (context.projectId === projectIdFromUrl) {
            setProjectContext(context);
            // Set default frameworks if available
            if (context.defaultSourceLang) {
              setSourceLang(context.defaultSourceLang);
            }
            return;
          }
        } catch (e) {
          console.error('Failed to parse project context:', e);
        }
      }
      // Just use project ID if no full context
      setProjectContext({ projectId: projectIdFromUrl, orgId: '' });
    }
  }, [searchParams]);

  // Clear project context
  const handleClearProjectContext = () => {
    setProjectContext(null);
    sessionStorage.removeItem('translationContext');
    // Remove project param from URL
    router.replace('/');
  };

  const frameworkMappings = [
    { value: "pytorch", sourceLabel: "PyTorch", targetLabel: "JAX", targetValue: "jax", language: "Python", extensions: ['.py'] },
    { value: "python2", sourceLabel: "Python 2", targetLabel: "Python 3", targetValue: "python3", language: "Python", extensions: ['.py'] },
    { value: "java8", sourceLabel: "Java 8", targetLabel: "Java 17", targetValue: "java17", language: "Java", extensions: ['.java'] },
    { value: "dotnet4", sourceLabel: ".NET 4", targetLabel: ".NET 6", targetValue: "dotnet6", language: "C#", extensions: ['.cs'] },
    { value: "javascript", sourceLabel: "JavaScript", targetLabel: "TypeScript", targetValue: "typescript", language: "JavaScript", extensions: ['.js'] },
    { value: "angularjs", sourceLabel: "AngularJS", targetLabel: "React", targetValue: "react", language: "JavaScript", extensions: ['.js'] },
  ];

  const currentMapping = frameworkMappings.find(m => m.value === sourceLang) || frameworkMappings[0];

  const validateCodeLanguage = (code: string, expectedLang: string): boolean => {
    // For JavaScript/TypeScript, we can actually validate syntax
    if (expectedLang === 'javascript') {
      try {
        // Try to parse as a function body
        new Function(code);
        return true;
      } catch (e) {
        // If it fails, it might be because it's not a valid function body
        // but could still be valid code (e.g., import statements)
        // So we'll be lenient and only fail on clearly invalid syntax
        const error = (e as Error).message;
        if (error.includes('Unexpected') || error.includes('Invalid')) {
          return false;
        }
        return true;
      }
    }

    // For Python, check basic syntax structure
    if (expectedLang === 'pytorch' || expectedLang === 'python2') {
      // Check for balanced parentheses, brackets, and braces
      const brackets = { '(': ')', '[': ']', '{': '}' };
      const stack: string[] = [];
      
      for (const char of code) {
        if (char in brackets) {
          stack.push(brackets[char as keyof typeof brackets]);
        } else if (Object.values(brackets).includes(char)) {
          if (stack.pop() !== char) return false;
        }
      }
      
      if (stack.length > 0) return false;

      // Check for basic Python syntax indicators
      const lines = code.split('\n').filter(line => line.trim());
      if (lines.length === 0) return false;

      // Check for obvious syntax errors like mismatched quotes
      const singleQuotes = (code.match(/'/g) || []).length;
      const doubleQuotes = (code.match(/"/g) || []).length;
      if (singleQuotes % 2 !== 0 || doubleQuotes % 2 !== 0) return false;

      return true;
    }

    // For Java, check basic syntax structure
    if (expectedLang === 'java8') {
      // Check for balanced braces and parentheses
      let braceCount = 0;
      let parenCount = 0;
      
      for (const char of code) {
        if (char === '{') braceCount++;
        if (char === '}') braceCount--;
        if (char === '(') parenCount++;
        if (char === ')') parenCount--;
        
        if (braceCount < 0 || parenCount < 0) return false;
      }
      
      if (braceCount !== 0 || parenCount !== 0) return false;

      // Check for basic Java syntax
      if (!code.includes('class') && !code.includes('interface')) return false;

      return true;
    }

    // For C#/.NET, check basic syntax structure
    if (expectedLang === 'dotnet4') {
      // Check for balanced braces and parentheses
      let braceCount = 0;
      let parenCount = 0;
      
      for (const char of code) {
        if (char === '{') braceCount++;
        if (char === '}') braceCount--;
        if (char === '(') parenCount++;
        if (char === ')') parenCount--;
        
        if (braceCount < 0 || parenCount < 0) return false;
      }
      
      if (braceCount !== 0 || parenCount !== 0) return false;

      // Check for basic C# syntax
      if (!code.includes('namespace') && !code.includes('class') && !code.includes('using')) {
        return false;
      }

      return true;
    }

    // Default to true if no validation available
    return true;
  };

  const handleTranslate = async () => {
    if (!sourceCode.trim()) {
      setValidationError("Please enter some code to translate");
      return;
    }

    // Validate code matches selected framework
    if (!validateCodeLanguage(sourceCode, sourceLang)) {
      const errorMsg = `The code you pasted contains invalid syntax. Please check your code or select the correct source.`;
      setValidationError(errorMsg);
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
    setValidationError(null);

    try {
      const result = await translateCode(
        {
          code: sourceCode,
          source_framework: currentMapping.value, // Always pass the selected framework
          target_framework: currentMapping.targetValue,
          project_id: projectContext?.projectId || undefined,
        },
        token
      );
      if (projectContext?.projectId) {
        toast.success(`Translation saved to project "${projectContext.projectName || 'Project'}"`);
      }

      setTranslationResult(result);
      setLastError(null);

      // Send email notification if enabled
      await sendEmailNotification(
        currentMapping.value, // Use selected framework, not null
        currentMapping.targetValue,
        true
      );
    } catch (error) {
      console.error("Translation error:", error);
      const errorMessage = error instanceof Error ? error.message : "Translation failed. Please try again.";
      setLastError(errorMessage);
      toast.error(errorMessage);

      // Send failure email notification if enabled
      await sendEmailNotification(
        currentMapping.value, // Use selected framework, not null
        currentMapping.targetValue,
        false
      );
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
    setValidationError(null);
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
    const validExtensions = currentMapping.extensions;
    
    return files
      .filter(file => {
        const fileName = file.name.toLowerCase();
        
        // Skip hidden/system files
        if (fileName.startsWith('.') || fileName.startsWith('__')) {
          console.log(`Skipping system file: ${file.name}`);
          return false;
        }
        
        // Check if it matches the expected extension
        const hasValidExtension = validExtensions.some(ext => fileName.endsWith(ext));
        if (!hasValidExtension) {
          console.log(`${file.name} skipped - invalid extension`);
          return false;
        }
        
        // Validate file size (1MB limit)
        if (file.size > 1024 * 1024) {
          console.log(`${file.name} exceeds 1MB limit`);
          return false;
        }
        
        // Skip empty files
        if (file.size === 0) {
          console.log(`${file.name} skipped - file is empty`);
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
      setValidationError(`No valid ${currentMapping.language} files found. Please upload ${currentMapping.extensions.join(' or ')} files that match the selected ${currentMapping.sourceLabel} translation.`);
      return;
    }
    
    const tree = buildFileTree(processedFiles);
    console.log('Built tree:', tree);
    setUploadedFiles(tree);
    setValidationError(null);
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
      setValidationError("Please select at least one file to translate");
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
    setValidationError(null);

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
          target_framework: currentMapping.targetValue,
          source_framework: currentMapping.value,
          project_id: projectContext?.projectId,
        },
        token
      );

      setBatchResults(result);
      setLastError(null);

      // Send email notification if enabled
      await sendEmailNotification(
        currentMapping.value,
        currentMapping.targetValue,
        result.successful > 0,
        result.total_files
      );
    } catch (error) {
      console.error("Batch translation error:", error);
      const errorMessage = error instanceof Error ? error.message : "Batch translation failed. Please try again.";
      setLastError(errorMessage);

      // Send failure email notification if enabled
      await sendEmailNotification(
        currentMapping.value,
        currentMapping.targetValue,
        false,
        selectedFiles.length
      );
    } finally {
      setIsLoading(false);
    }
  };

  // Handle repository translation
  const handleRepoTranslate = async () => {
    if (!repoUrl.trim()) {
      setValidationError("Please enter a repository URL");
      return;
    }

    // Basic URL validation
    try {
      const url = new URL(repoUrl);
      if (!['github.com', 'gitlab.com'].includes(url.hostname)) {
        setValidationError("Only GitHub and GitLab repositories are supported");
        return;
      }
    } catch (e) {
      setValidationError("Please enter a valid repository URL");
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
    setValidationError(null);

    try {
      const result = await translateRepo(
        {
          repo_url: repoUrl,
          target_framework: currentMapping.targetValue,
          source_framework: currentMapping.value,
          project_id: projectContext?.projectId,
        },
        token
      );

      // Convert RepoTranslationResponse to BatchTranslationResponse for display
      setBatchResults({
        results: result.results,
        total_files: result.total_files,
        successful: result.successful,
        failed: result.failed,
        target_framework: result.target_framework,
        source_framework: result.source_framework,
      });
      setLastError(null);
      
      if (result.successful > 0) {
        toast.success(`Successfully translated ${result.successful} of ${result.total_files} files from repository`);
      } else {
        toast.error(`Failed to translate files from repository`);
      }

      // Send email notification if enabled
      await sendEmailNotification(
        currentMapping.value,
        currentMapping.targetValue,
        result.successful > 0,
        result.total_files
      );
    } catch (error) {
      console.error("Repository translation error:", error);
      let errorMessage = "Repository translation failed. Please try again.";
      
      if (error instanceof Error) {
        errorMessage = error.message;
        
        // Provide helpful error messages for common issues
        if (errorMessage.includes('rate limit') || errorMessage.includes('limit reached')) {
          errorMessage = `${errorMessage} You've reached your daily limit for repository translations.`;
        } else if (errorMessage.includes('not found') || errorMessage.includes('404')) {
          errorMessage = "Repository not found or is private. Please check the URL and ensure the repository is public.";
        } else if (errorMessage.includes('timeout')) {
          errorMessage = "Repository clone timed out. The repository may be too large or the connection is slow.";
        } else if (errorMessage.includes('No code files found')) {
          errorMessage = `No ${currentMapping.language} files (${currentMapping.extensions.join(', ')}) found in the repository.`;
        }
      }
      
      setLastError(errorMessage);
      toast.error(errorMessage);

      // Send failure email notification if enabled
      await sendEmailNotification(
        currentMapping.value,
        currentMapping.targetValue,
        false
      );
    } finally {
      setIsLoading(false);
    }
  };

  // Helper function to check if email notifications are enabled
  const shouldSendEmail = (): boolean => {
    try {
      const saved = localStorage.getItem('notification-preferences');
      if (saved) {
        const prefs = JSON.parse(saved);
        return prefs.emailOnComplete === true;
      }
    } catch (e) {
      console.error('Failed to check notification preferences');
    }
    return false;
  };

  // Helper function to send email notification
  const sendEmailNotification = async (
    sourceFramework: string | null,
    targetFramework: string,
    success: boolean,
    fileCount?: number
  ) => {
    if (!shouldSendEmail() || !token) return;
    
    const user = useAppStore.getState().user;
    if (!user?.email) return;

    try {
      await sendTranslationEmail(token, {
        user_email: user.email,
        source_framework: sourceFramework,
        target_framework: targetFramework,
        success,
        file_count: fileCount,
      });
    } catch (error) {
      // Email sending is non-critical, just log the error
      console.error('Failed to send email notification:', error);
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
                <h1 className="text-2xl font-bold text-white">Migrately</h1>
                <p className="text-sm text-purple-300">Migrate your team's code with ease</p>
              </div>
            </div>
            <div className="flex items-center gap-3">
              {rateLimitInfo && (
                <div className="flex flex-col items-end gap-1 mr-4 px-4 py-2 bg-white/5 rounded-lg">
                  <div className={`px-3 py-1 rounded-full text-xs font-bold ${
                    rateLimitInfo.tier === "pro" 
                      ? "bg-gradient-to-r from-yellow-500 to-orange-500 text-white" 
                      : rateLimitInfo.tier === "premium"
                      ? "bg-gradient-to-r from-purple-500 to-pink-500 text-white"
                      : "bg-gray-600 text-gray-200"
                  }`}>
                    {rateLimitInfo.tier === "pro" ? "💎 PRO" : rateLimitInfo.tier === "premium" ? "⭐ PREMIUM" : "🆓 FREE"}
                  </div>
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
                href="/about"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <Sparkles className="w-4 h-4" />
                About
              </Link>
              <Link
                href="/profile"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <User className="w-4 h-4" />
                Profile
              </Link>
              <Link
                href="/pricing"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <DollarSign className="w-4 h-4" />
                Pricing
              </Link>
              <Link
                href="/history"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <History className="w-4 h-4" />
                History
              </Link>
              <Link
                href="/organizations"
                className="flex items-center gap-2 px-4 py-2 text-sm text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
              >
                <Building2 className="w-4 h-4" />
                Organizations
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

      <main className="flex-1 container mx-auto px-4 py-8">
        {/* Project Context Banner */}
        {projectContext && (
          <div className="mb-6 backdrop-blur-sm bg-purple-500/20 border border-purple-500/30 rounded-xl p-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <FolderOpen className="w-5 h-5 text-purple-400" />
                <div>
                  <p className="text-white font-medium">
                    Translating for: <span className="text-purple-300">{projectContext.projectName || 'Project'}</span>
                  </p>
                  <p className="text-white/60 text-sm">
                    Translations will be saved to this project
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Link
                  href={`/organizations/${projectContext.orgId}/projects/${projectContext.projectId}`}
                  className="px-4 py-2 bg-white/10 text-white rounded-lg hover:bg-white/20 text-sm"
                >
                  View Project
                </Link>
                <button
                  onClick={handleClearProjectContext}
                  className="px-4 py-2 bg-white/5 text-white/60 rounded-lg hover:bg-white/10 text-sm"
                >
                  Cancel
                </button>
              </div>
            </div>
          </div>
        )}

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
              <button
                onClick={() => setUploadMode('repo')}
                disabled={!rateLimitInfo?.repo.enabled}
                className={`px-6 py-3 rounded-lg font-medium transition-all duration-200 ${
                  uploadMode === 'repo'
                    ? 'bg-gradient-to-r from-yellow-500 to-orange-500 text-white shadow-lg shadow-yellow-500/25'
                    : !rateLimitInfo?.repo.enabled
                    ? 'bg-white/5 text-white/30 cursor-not-allowed'
                    : 'bg-white/5 text-white/60 hover:bg-white/10 hover:text-white'
                }`}
                title={!rateLimitInfo?.repo.enabled ? 'Upgrade to Pro to upload repositories' : ''}
              >
                📦 Upload Repository {!rateLimitInfo?.repo.enabled && '🔒'}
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
                    <div className="flex items-center gap-2">
                      <label htmlFor="source-lang" className="text-sm text-white/60">Source:</label>
                      <select
                        id="source-lang"
                        className="bg-white/10 border border-white/20 text-white rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-purple-500"
                        value={sourceLang}
                        onChange={(e) => {
                          setSourceLang(e.target.value);
                          setValidationError(null);
                        }}
                        disabled={isLoading}
                      >
                        {frameworkMappings.map((mapping) => (
                          <option key={mapping.value} value={mapping.value} className="bg-slate-800">
                            {mapping.sourceLabel}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>
                <div className="backdrop-blur-sm bg-black/20 border-x border-b border-white/10 rounded-b-xl overflow-hidden relative h-[calc(100vh-350px)] min-h-[350px]">
                  <CodeEditor
                    value={sourceCode}
                    onChange={(value) => {
                      setSourceCode(value);
                      setValidationError(null);
                    }}
                    placeholder={`Paste your ${currentMapping.sourceLabel} code here...`}
                    disabled={isLoading}
                    language={currentMapping.language.toLowerCase()}
                    className="h-full"
                  />
                  {isLoading && (
                    <div className="absolute inset-0 bg-black/20 backdrop-blur-sm flex items-center justify-center">
                      <div className="text-white/60 text-sm">Processing...</div>
                    </div>
                  )}
                </div>
                {validationError && (
                  <div className="mt-2 p-3 bg-red-500/20 border border-red-500/30 rounded-lg">
                    <p className="text-sm text-red-200">⚠️ {validationError}</p>
                  </div>
                )}
              </div>

              {/* Right Panel - Settings */}
              <div className="flex flex-col">
                <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-t-xl p-4">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-pink-400" />
                    <h2 className="font-semibold text-white">Translation Settings</h2>
                  </div>
                </div>
                <div className="backdrop-blur-sm bg-black/20 border-x border-b border-white/10 rounded-b-xl p-6 h-[calc(100vh-350px)] min-h-[350px] flex flex-col">
                  <div className="space-y-4 flex-grow">
                    <div className="p-4 bg-purple-500/10 border border-purple-500/20 rounded-lg">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-sm text-white/60">Translation Path:</span>
                      </div>
                      <div className="flex items-center gap-3">
                        <div className="px-4 py-2 bg-white/10 rounded-lg text-white font-medium">
                          {currentMapping.sourceLabel}
                        </div>
                        <ArrowRight className="w-5 h-5 text-purple-400" />
                        <div className="px-4 py-2 bg-gradient-to-r from-purple-500 to-pink-500 rounded-lg text-white font-medium">
                          {currentMapping.targetLabel}
                        </div>
                      </div>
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
                        Translating your code (this may take a moment)...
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
                    disabled={!sourceCode || isLoading || !!validationError}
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
                {/* Source Framework Selection */}
                <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                  <label htmlFor="file-source-lang" className="block text-white/80 font-medium mb-3">
                    Source Framework
                  </label>
                  <select
                    id="file-source-lang"
                    className="w-full bg-white/10 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
                    value={sourceLang}
                    onChange={(e) => {
                      setSourceLang(e.target.value);
                      setUploadedFiles([]);
                      setValidationError(null);
                    }}
                    disabled={isLoading}
                  >
                    {frameworkMappings.map((mapping) => (
                      <option key={mapping.value} value={mapping.value} className="bg-slate-800">
                        {mapping.sourceLabel} → {mapping.targetLabel}
                      </option>
                    ))}
                  </select>
                  <p className="mt-2 text-sm text-white/60">
                    Only {currentMapping.language} files ({currentMapping.extensions.join(', ')}) will be accepted
                  </p>
                </div>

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
                          <span>Translate {getSelectedFilesCount()} Selected File(s) to {currentMapping.targetLabel}</span>
                          <ArrowRight className="w-5 h-5" />
                        </>
                      )}
                    </button>
                  </>
                )}
              </div>
            )}

            {/* Repository Upload Mode */}
            {uploadMode === 'repo' && (
              <div className="space-y-6">
                {/* Source Framework Selection */}
                <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                  <label htmlFor="repo-source-lang" className="block text-white/80 font-medium mb-3">
                    Source Framework
                  </label>
                  <select
                    id="repo-source-lang"
                    className="w-full bg-white/10 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-yellow-500"
                    value={sourceLang}
                    onChange={(e) => {
                      setSourceLang(e.target.value);
                      setValidationError(null);
                    }}
                    disabled={isLoading}
                  >
                    {frameworkMappings.map((mapping) => (
                      <option key={mapping.value} value={mapping.value} className="bg-slate-800">
                        {mapping.sourceLabel} → {mapping.targetLabel}
                      </option>
                    ))}
                  </select>
                  <p className="mt-2 text-sm text-white/60">
                    Only {currentMapping.language} files ({currentMapping.extensions.join(', ')}) will be translated
                  </p>
                </div>

                {/* Repository URL Input */}
                <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                  <label htmlFor="repo-url" className="block text-white/80 font-medium mb-3">
                    Repository URL
                  </label>
                  <input
                    id="repo-url"
                    type="url"
                    placeholder="https://github.com/username/repo or https://gitlab.com/username/repo"
                    className="w-full bg-white/10 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-yellow-500 placeholder-white/40"
                    value={repoUrl}
                    onChange={(e) => {
                      setRepoUrl(e.target.value);
                      setValidationError(null);
                    }}
                    disabled={isLoading}
                  />
                  <p className="mt-2 text-sm text-white/60">
                    Enter a public GitHub or GitLab repository URL. The repository will be cloned and all matching code files will be translated.
                  </p>
                </div>

                {/* Translate Button */}
                <button
                  className="w-full bg-gradient-to-r from-yellow-500 to-orange-500 hover:from-yellow-600 hover:to-orange-600 text-white font-semibold py-4 px-8 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2 transition-all duration-200 shadow-lg shadow-yellow-500/25"
                  onClick={handleRepoTranslate}
                  disabled={isLoading || !repoUrl.trim()}
                >
                  {isLoading ? (
                    <>
                      <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                      </svg>
                      <span>Cloning and translating repository...</span>
                    </>
                  ) : (
                    <>
                      <span>Translate Repository to {currentMapping.targetLabel}</span>
                      <ArrowRight className="w-5 h-5" />
                    </>
                  )}
                </button>

                {/* Rate Limit Info */}
                {rateLimitInfo?.repo && (
                  <div className="backdrop-blur-sm bg-yellow-500/10 border border-yellow-500/20 rounded-xl p-4">
                    <p className="text-white/80 text-sm text-center">
                      📊 Repository uploads today: <span className="font-bold text-yellow-400">{rateLimitInfo.repo.used} / {rateLimitInfo.repo.limit}</span>
                    </p>
                  </div>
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
                              <div className="text-sm text-white/60 mb-2">Original ({currentMapping.sourceLabel})</div>
                              <pre className="bg-black/40 p-4 rounded-lg overflow-x-auto text-sm text-white/80 max-h-96 overflow-y-auto">
                                <code>{result.original_content}</code>
                              </pre>
                            </div>
                            <div>
                              <div className="text-sm text-white/60 mb-2">Translated ({currentMapping.targetLabel})</div>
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

// Main export with Suspense wrapper
export default function Home() {
  return (
    <Suspense fallback={
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    }>
      <HomeContent />
    </Suspense>
  );
}
