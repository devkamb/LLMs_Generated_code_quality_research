'use client';

import { useState, useEffect, useCallback, useRef, Suspense } from 'react';
import { useRouter, useParams } from 'next/navigation';
import { useAppStore } from '@/store/store';
import { useToast } from '@/components/Toast';
import { 
  getProjectTranslations, 
  getProjectStats,
  getOrganization,
  getProject,
  type ProjectTranslationsResponse,
  type ProjectStats,
  type Organization,
  type Project
} from '@/lib/api';
import { 
  FolderOpen, 
  ArrowLeft, 
  Plus, 
  Activity, 
  TrendingUp, 
  Clock, 
  CheckCircle2, 
  XCircle,
  Code2,
  Calendar,
  BarChart3,
  Copy,
  Check,
  ChevronDown,
  ChevronUp,
  FileCode,
  Users
} from 'lucide-react';
import Link from 'next/link';
import CodeBlock from '@/components/CodeBlock';


// Extract main component
function ProjectDetailContent() {
  const router = useRouter();
  const params = useParams();
  const orgId = params.org_id as string;
  const projectId = params.project_id as string;
  const { isAuthenticated, token, user } = useAppStore();
  const toast = useToast();
  
  const [organization, setOrganization] = useState<Organization | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [translations, setTranslations] = useState<ProjectTranslationsResponse | null>(null);
  const [stats, setStats] = useState<ProjectStats | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [currentPage, setCurrentPage] = useState(1);
  const [activeTab, setActiveTab] = useState<'translations' | 'stats'>('translations');
  const [hasCheckedAuth, setHasCheckedAuth] = useState(false);
  const [expandedTranslations, setExpandedTranslations] = useState<Set<string>>(new Set());
  const [copiedStates, setCopiedStates] = useState<Record<string, 'source' | 'translated' | null>>({});
  
  const hasFetchedRef = useRef(false);
  const toastRef = useRef(toast);

  useEffect(() => {
    toastRef.current = toast;
  }, [toast]);

  // Auth check
  useEffect(() => {
    const timer = setTimeout(() => {
      setHasCheckedAuth(true);
      if (!isAuthenticated) {
        router.push('/login');
      }
    }, 100);
    return () => clearTimeout(timer);
  }, [isAuthenticated, router]);

  // Fetch organization
  const fetchOrganization = useCallback(async () => {
    if (!token || !orgId) return;
    try {
      const data = await getOrganization(token, orgId);
      setOrganization(data);
    } catch (error) {
      console.error('Failed to fetch organization:', error);
    }
  }, [token, orgId]);

  // Fetch project details
  const fetchProject = useCallback(async () => {
    if (!token || !projectId) return;
    try {
      const data = await getProject(token, projectId);
      setProject(data);
    } catch (error) {
      if (error instanceof Error) {
        if (error.message.includes('404')) {
          toastRef.current.error('Project not found');
          router.push(`/organizations/${orgId}/projects`);
        } else {
          console.error('Failed to fetch project:', error);
          toastRef.current.error('Failed to load project');
        }
      }
    }
  }, [token, projectId, orgId, router]);

  // Fetch translations
  const fetchTranslations = useCallback(async (page: number = 1) => {
    if (!token || !projectId) return;
    try {
      const data = await getProjectTranslations(token, projectId, page, 10);
      setTranslations(data);
    } catch (error) {
      console.error('Failed to fetch translations:', error);
    }
  }, [token, projectId]);

  // Fetch stats
  const fetchStats = useCallback(async () => {
    if (!token || !projectId) return;
    try {
      const data = await getProjectStats(token, projectId);
      setStats(data);
    } catch (error) {
      console.error('Failed to fetch stats:', error);
    }
  }, [token, projectId]);

  // Load all data
  useEffect(() => {
    const loadData = async () => {
      if (hasCheckedAuth && isAuthenticated && token && !hasFetchedRef.current) {
        hasFetchedRef.current = true;
        setIsLoading(true);
        try {
          await Promise.all([
            fetchOrganization(),
            fetchProject(),
            fetchTranslations(1),
            fetchStats()
          ]);
        } catch {
          hasFetchedRef.current = false;
        } finally {
          setIsLoading(false);
        }
      }
    };
    loadData();
  }, [hasCheckedAuth, isAuthenticated, token, fetchOrganization, fetchProject, fetchTranslations, fetchStats]);

  // Handle new translation - redirect to home with project context
  const handleNewTranslation = () => {
    const projectContext = {
      projectId,
      orgId,
      projectName: project?.name,
      defaultSourceLang: project?.default_source_lang,
      defaultTargetLang: project?.default_target_lang
    };
    sessionStorage.setItem('translationContext', JSON.stringify(projectContext));
    router.push(`/?project=${projectId}`);
  };

  // Handle page change
  const handlePageChange = (page: number) => {
    setCurrentPage(page);
    fetchTranslations(page);
  };

  // Toggle translation expansion
  const toggleExpansion = (id: string) => {
    setExpandedTranslations(prev => {
      const newSet = new Set(prev);
      if (newSet.has(id)) {
        newSet.delete(id);
      } else {
        newSet.add(id);
      }
      return newSet;
    });
  };

  // Handle copy
  const handleCopy = async (text: string, translationId: string, type: 'source' | 'translated') => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedStates(prev => ({ ...prev, [translationId]: type }));
      setTimeout(() => {
        setCopiedStates(prev => ({ ...prev, [translationId]: null }));
      }, 2000);
    } catch (err) {
      console.error('Failed to copy:', err);
      toastRef.current.error('Failed to copy to clipboard');
    }
  };

  // Get language for syntax highlighting
  const getLanguageForHighlight = (lang: string | null): string => {
    if (!lang) return 'python';
    const l = lang.toLowerCase();
    if (l.includes('python') || l.includes('pytorch') || l.includes('jax')) return 'python';
    if (l.includes('javascript') || l.includes('js')) return 'javascript';
    if (l.includes('typescript') || l.includes('ts')) return 'typescript';
    if (l.includes('java')) return 'java';
    if (l.includes('c#') || l.includes('csharp') || l.includes('dotnet')) return 'csharp';
    return 'python';
  };

  if (!hasCheckedAuth || isLoading) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    );
  }

  if (!isAuthenticated || !project) return null;

  const totalPages = translations ? Math.ceil(translations.total / translations.per_page) : 1;

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <Link
                href={`/organizations/${orgId}/projects`}
                className="p-2 hover:bg-white/10 rounded-lg transition-colors"
              >
                <ArrowLeft className="w-5 h-5 text-white" />
              </Link>
              <div>
                <h1 className="text-2xl font-bold text-white flex items-center gap-2">
                  <FolderOpen className="w-6 h-6" />
                  {project.name}
                </h1>
                <p className="text-white/60 text-sm">
                  {organization?.name} • {project.description || 'No description'}
                </p>
              </div>
            </div>
            <button
              onClick={handleNewTranslation}
              className="px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold hover:shadow-lg flex items-center gap-2"
            >
              <Plus className="w-5 h-5" />
              New Translation
            </button>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8">
        {/* Project Info Bar */}
        {(project.default_source_lang || project.default_target_lang) && (
          <div className="backdrop-blur-sm bg-purple-500/10 border border-purple-500/20 rounded-xl p-4 mb-6">
            <div className="flex items-center gap-4">
              <Code2 className="w-5 h-5 text-purple-400" />
              <span className="text-white/80">
                Default Migration: <span className="text-purple-300 font-semibold">
                  {project.default_source_lang || 'Any'} → {project.default_target_lang || 'Any'}
                </span>
              </span>
            </div>
          </div>
        )}

        {/* Tabs */}
        <div className="flex gap-2 mb-6">
          <button
            onClick={() => setActiveTab('translations')}
            className={`px-4 py-2 rounded-lg font-medium transition-colors ${
              activeTab === 'translations'
                ? 'bg-purple-500 text-white'
                : 'bg-white/5 text-white/60 hover:bg-white/10'
            }`}
          >
            Translations ({translations?.total || 0})
          </button>
          <button
            onClick={() => setActiveTab('stats')}
            className={`px-4 py-2 rounded-lg font-medium transition-colors ${
              activeTab === 'stats'
                ? 'bg-purple-500 text-white'
                : 'bg-white/5 text-white/60 hover:bg-white/10'
            }`}
          >
            Statistics
          </button>
        </div>

        {/* Translations Tab */}
        {activeTab === 'translations' && (
          <>
            {translations && translations.translations.length > 0 ? (
              <div className="space-y-4">
                {translations.translations.map((translation) => {
                  const isExpanded = expandedTranslations.has(translation.id);
                  const copiedState = copiedStates[translation.id];
                  
                  return (
                    <div
                      key={translation.id}
                      className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl overflow-hidden transition-all"
                    >
                      {/* Header - Always visible */}
                      <button
                        onClick={() => toggleExpansion(translation.id)}
                        className={`w-full p-4 text-left transition-colors hover:bg-white/5 ${
                          translation.status === 'completed' 
                            ? 'border-l-4 border-l-green-500' 
                            : 'border-l-4 border-l-red-500'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-4">
                            <div className={`p-2 rounded-lg ${
                              translation.status === 'completed' 
                                ? 'bg-green-500/20' 
                                : 'bg-red-500/20'
                            }`}>
                              {translation.status === 'completed' 
                                ? <CheckCircle2 className="w-5 h-5 text-green-400" />
                                : <XCircle className="w-5 h-5 text-red-400" />
                              }
                            </div>
                            <div>
                              <div className="flex items-center gap-2 mb-1">
                                <span className="px-2 py-1 bg-purple-500/20 text-purple-300 rounded text-sm font-medium">
                                  {translation.source_lang || 'Unknown'}
                                </span>
                                <ArrowLeft className="w-4 h-4 text-white/40 rotate-180" />
                                <span className="px-2 py-1 bg-pink-500/20 text-pink-300 rounded text-sm font-medium">
                                  {translation.target_lang}
                                </span>
                              </div>
                              <p className="text-white/50 text-sm">
                                {new Date(translation.created_at).toLocaleString()}
                              </p>
                            </div>
                          </div>
                          <div className="flex items-center gap-4">
                            {translation.duration_ms && (
                              <div className="flex items-center gap-1 text-white/50 text-sm">
                                <Clock className="w-4 h-4" />
                                {(translation.duration_ms / 1000).toFixed(2)}s
                              </div>
                            )}
                            {translation.model_used && (
                              <span className="text-white/40 text-sm hidden md:block">
                                {translation.model_used}
                              </span>
                            )}
                            {isExpanded ? (
                              <ChevronUp className="w-5 h-5 text-white/60" />
                            ) : (
                              <ChevronDown className="w-5 h-5 text-white/60" />
                            )}
                          </div>
                        </div>
                      </button>

                      {/* Expanded Content */}
                      {isExpanded && (
                        <div className="border-t border-white/10 p-4">
                          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                            {/* Source Code */}
                            <div className="space-y-2">
                              <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2">
                                  <FileCode className="w-4 h-4 text-purple-400" />
                                  <h4 className="text-white font-medium">
                                    Source ({translation.source_lang || 'Unknown'})
                                  </h4>
                                </div>
                                <button
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    handleCopy(translation.source_code, translation.id, 'source');
                                  }}
                                  className="flex items-center gap-1 px-2 py-1 text-sm text-white/60 hover:text-white hover:bg-white/10 rounded transition-colors"
                                >
                                  {copiedState === 'source' ? (
                                    <>
                                      <Check className="w-4 h-4 text-green-400" />
                                      <span className="text-green-400">Copied!</span>
                                    </>
                                  ) : (
                                    <>
                                      <Copy className="w-4 h-4" />
                                      <span>Copy</span>
                                    </>
                                  )}
                                </button>
                              </div>
                              <div className="rounded-lg overflow-hidden border border-white/10">
                                <CodeBlock
                                  code={translation.source_code}
                                  language={getLanguageForHighlight(translation.source_lang)}
                                  showLineNumbers={true}
                                  maxHeight="300px"
                                  className="border-0"
                                />
                              </div>
                            </div>

                            {/* Translated Code */}
                            <div className="space-y-2">
                              <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2">
                                  <FileCode className="w-4 h-4 text-green-400" />
                                  <h4 className="text-white font-medium">
                                    Translated ({translation.target_lang})
                                  </h4>
                                </div>
                                {translation.translated_code && (
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleCopy(translation.translated_code!, translation.id, 'translated');
                                    }}
                                    className="flex items-center gap-1 px-2 py-1 text-sm text-white/60 hover:text-white hover:bg-white/10 rounded transition-colors"
                                  >
                                    {copiedState === 'translated' ? (
                                      <>
                                        <Check className="w-4 h-4 text-green-400" />
                                        <span className="text-green-400">Copied!</span>
                                      </>
                                    ) : (
                                      <>
                                        <Copy className="w-4 h-4" />
                                        <span>Copy</span>
                                      </>
                                    )}
                                  </button>
                                )}
                              </div>
                              <div className="rounded-lg overflow-hidden border border-green-500/30">
                                {translation.translated_code ? (
                                  <CodeBlock
                                    code={translation.translated_code}
                                    language={getLanguageForHighlight(translation.target_lang)}
                                    showLineNumbers={true}
                                    maxHeight="300px"
                                    className="border-0"
                                  />
                                ) : (
                                  <div className="bg-red-500/10 p-4 text-red-300 text-sm">
                                    Translation failed - no output available
                                  </div>
                                )}
                              </div>
                            </div>
                          </div>

                          {/* Translation Metadata */}
                          <div className="mt-4 pt-4 border-t border-white/10 flex flex-wrap gap-4 text-sm">
                            {translation.model_used && (
                              <div className="flex items-center gap-2 text-white/60">
                                <span className="text-white/40">Model:</span>
                                <span className="font-mono text-purple-300">{translation.model_used}</span>
                              </div>
                            )}
                            {translation.duration_ms && (
                              <div className="flex items-center gap-2 text-white/60">
                                <span className="text-white/40">Duration:</span>
                                <span>{translation.duration_ms}ms</span>
                              </div>
                            )}
                            <div className="flex items-center gap-2 text-white/60">
                              <span className="text-white/40">Status:</span>
                              <span className={translation.status === 'completed' ? 'text-green-400' : 'text-red-400'}>
                                {translation.status}
                              </span>
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}

                {/* Pagination */}
                {totalPages > 1 && (
                  <div className="flex justify-center items-center gap-2 mt-6">
                    <button
                      onClick={() => handlePageChange(currentPage - 1)}
                      disabled={currentPage === 1}
                      className="px-4 py-2 bg-white/5 text-white rounded-lg disabled:opacity-50 disabled:cursor-not-allowed hover:bg-white/10 transition-colors"
                    >
                      Previous
                    </button>
                    <div className="flex gap-1">
                      {Array.from({ length: Math.min(5, totalPages) }, (_, i) => {
                        let pageNum;
                        if (totalPages <= 5) {
                          pageNum = i + 1;
                        } else if (currentPage <= 3) {
                          pageNum = i + 1;
                        } else if (currentPage >= totalPages - 2) {
                          pageNum = totalPages - 4 + i;
                        } else {
                          pageNum = currentPage - 2 + i;
                        }
                        return (
                          <button
                            key={pageNum}
                            onClick={() => handlePageChange(pageNum)}
                            className={`w-10 h-10 rounded-lg font-medium transition-colors ${
                              currentPage === pageNum
                                ? 'bg-purple-500 text-white'
                                : 'bg-white/5 text-white/60 hover:bg-white/10'
                            }`}
                          >
                            {pageNum}
                          </button>
                        );
                      })}
                    </div>
                    <button
                      onClick={() => handlePageChange(currentPage + 1)}
                      disabled={currentPage === totalPages}
                      className="px-4 py-2 bg-white/5 text-white rounded-lg disabled:opacity-50 disabled:cursor-not-allowed hover:bg-white/10 transition-colors"
                    >
                      Next
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-12 text-center">
                <Code2 className="w-16 h-16 text-white/40 mx-auto mb-4" />
                <h3 className="text-xl font-bold text-white mb-2">No Translations Yet</h3>
                <p className="text-white/60 mb-6">Start translating code for this project</p>
                <button
                  onClick={handleNewTranslation}
                  className="px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold"
                >
                  Create First Translation
                </button>
              </div>
            )}
          </>
        )}

        {/* Stats Tab */}
        {activeTab === 'stats' && stats && (
          <div className="space-y-6">
            {/* Stats Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-white/60 text-sm">Total Translations</h3>
                  <Activity className="w-5 h-5 text-purple-400" />
                </div>
                <p className="text-3xl font-bold text-white">{stats.total_translations}</p>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-white/60 text-sm">Success Rate</h3>
                  <TrendingUp className="w-5 h-5 text-green-400" />
                </div>
                <p className="text-3xl font-bold text-white">{stats.success_rate.toFixed(1)}%</p>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-white/60 text-sm">Completed</h3>
                  <CheckCircle2 className="w-5 h-5 text-green-400" />
                </div>
                <p className="text-3xl font-bold text-white">{stats.completed}</p>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-white/60 text-sm">Avg Duration</h3>
                  <Clock className="w-5 h-5 text-blue-400" />
                </div>
                <p className="text-3xl font-bold text-white">
                  {(stats.avg_duration_ms / 1000).toFixed(2)}s
                </p>
              </div>
            </div>

            {/* Framework Usage */}
            <div className="grid md:grid-cols-2 gap-6">
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <h3 className="text-white font-semibold mb-4 flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-purple-400" />
                  Source Frameworks
                </h3>
                <div className="space-y-3">
                  {Object.entries(stats.source_frameworks).map(([framework, count]) => (
                    <div key={framework} className="flex items-center justify-between">
                      <span className="text-white/80">{framework}</span>
                      <span className="text-white font-semibold">{count}</span>
                    </div>
                  ))}
                  {Object.keys(stats.source_frameworks).length === 0 && (
                    <p className="text-white/50">No data yet</p>
                  )}
                </div>
              </div>

              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <h3 className="text-white font-semibold mb-4 flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-pink-400" />
                  Target Frameworks
                </h3>
                <div className="space-y-3">
                  {Object.entries(stats.target_frameworks).map(([framework, count]) => (
                    <div key={framework} className="flex items-center justify-between">
                      <span className="text-white/80">{framework}</span>
                      <span className="text-white font-semibold">{count}</span>
                    </div>
                  ))}
                  {Object.keys(stats.target_frameworks).length === 0 && (
                    <p className="text-white/50">No data yet</p>
                  )}
                </div>
              </div>
            </div>

            {/* Activity and Contributors Side by Side */}
            <div className="grid md:grid-cols-2 gap-6">
              {/* Recent Activity */}
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <h3 className="text-white font-semibold mb-4 flex items-center gap-2">
                  <Calendar className="w-5 h-5 text-blue-400" />
                  Recent Activity (Last 7 Days)
                </h3>
                <div className="flex items-end gap-2 h-32">
                  {stats.recent_activity.length > 0 ? (
                    stats.recent_activity.map((day, index) => {
                      const maxCount = Math.max(...stats.recent_activity.map(d => d.count));
                      const height = maxCount > 0 ? (day.count / maxCount) * 100 : 0;
                      return (
                        <div key={index} className="flex-1 flex flex-col items-center group relative">
                          <div
                            className="w-full bg-purple-500 rounded-t transition-all hover:bg-purple-400"
                            style={{ height: `${height}%`, minHeight: day.count > 0 ? '8px' : '0' }}
                          />
                          {/* Tooltip */}
                          <div className="absolute bottom-full mb-2 hidden group-hover:block bg-slate-800 text-white text-xs py-1 px-2 rounded shadow-lg whitespace-nowrap">
                            {day.count} translation{day.count !== 1 ? 's' : ''}
                          </div>
                          <span className="text-white/50 text-xs mt-2">
                            {new Date(day.date).toLocaleDateString('en-US', { weekday: 'short' })}
                          </span>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-white/50 text-center w-full">No activity in the last 7 days</p>
                  )}
                </div>
              </div>

              {/* Top Contributors */}
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <h3 className="text-white font-semibold mb-4 flex items-center gap-2">
                  <Users className="w-5 h-5 text-green-400" />
                  Top Contributors
                </h3>
                {stats.top_contributors && stats.top_contributors.length > 0 ? (
                  <div className="space-y-3">
                    {stats.top_contributors.map((contributor, index) => {
                      const maxCount = Math.max(...stats.top_contributors.map(c => c.translation_count));
                      const percentage = (contributor.translation_count / maxCount) * 100;
                      return (
                        <div key={index} className="space-y-1">
                          <div className="flex items-center justify-between text-sm">
                            <span className="text-white/80 truncate flex-1 mr-2">
                              {index + 1}. {contributor.user_name}
                            </span>
                            <span className="text-white font-semibold">
                              {contributor.translation_count}
                            </span>
                          </div>
                          <div className="w-full bg-white/10 rounded-full h-2 overflow-hidden">
                            <div
                              className="bg-gradient-to-r from-green-500 to-green-400 h-full rounded-full transition-all duration-500"
                              style={{ width: `${percentage}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="text-white/50 text-center py-8">No contributors yet</p>
                )}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

// Main export with Suspense
export default function ProjectDetailPage() {
  return (
    <Suspense fallback={
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    }>
      <ProjectDetailContent />
    </Suspense>
  );
}