'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import { useRouter, useParams } from 'next/navigation';
import { useAppStore } from '@/store/store';
import { useToast } from '@/components/Toast';
import { 
  getProjectTranslations, 
  getProjectStats,
  type ProjectTranslationsResponse,
  type ProjectStats 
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
  BarChart3
} from 'lucide-react';
import Link from 'next/link';

interface Project {
  id: string;
  organization_id: string;
  name: string;
  description: string | null;
  default_source_lang: string | null;
  default_target_lang: string | null;
  is_archived: boolean;
  created_at: string;
}

interface Organization {
  id: string;
  name: string;
  slug: string;
  owner_id: string;
}

export default function ProjectDetailPage() {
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
      const response = await fetch(
        `${process.env.NEXT_PUBLIC_API_URL}/organizations/${orgId}`,
        { headers: { Authorization: `Bearer ${token}` } }
      );
      if (response.ok) {
        setOrganization(await response.json());
      }
    } catch (error) {
      console.error('Failed to fetch organization:', error);
    }
  }, [token, orgId]);

  // Fetch project details
  const fetchProject = useCallback(async () => {
    if (!token || !projectId) return;
    try {
      const response = await fetch(
        `${process.env.NEXT_PUBLIC_API_URL}/projects/${projectId}`,
        { headers: { Authorization: `Bearer ${token}` } }
      );
      if (response.ok) {
        setProject(await response.json());
      } else if (response.status === 404) {
        toastRef.current.error('Project not found');
        router.push(`/organizations/${orgId}/projects`);
      }
    } catch (error) {
      console.error('Failed to fetch project:', error);
      toastRef.current.error('Failed to load project');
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
            Translations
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
                {translations.translations.map((translation) => (
                  <div
                    key={translation.id}
                    className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 hover:bg-white/10 transition-all"
                  >
                    <div className="flex items-start justify-between mb-4">
                      <div className="flex items-center gap-3">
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
                          <p className="text-white font-medium">
                            {translation.source_lang || 'Unknown'} → {translation.target_lang}
                          </p>
                          <p className="text-white/50 text-sm">
                            {new Date(translation.created_at).toLocaleString()}
                          </p>
                        </div>
                      </div>
                      {translation.duration_ms && (
                        <div className="flex items-center gap-1 text-white/50 text-sm">
                          <Clock className="w-4 h-4" />
                          {(translation.duration_ms / 1000).toFixed(2)}s
                        </div>
                      )}
                    </div>
                    
                    {/* Code Preview */}
                    <div className="grid md:grid-cols-2 gap-4">
                      <div>
                        <p className="text-white/40 text-xs mb-2">Source Code</p>
                        <div className="bg-black/30 rounded-lg p-3 max-h-32 overflow-auto">
                          <pre className="text-white/80 text-sm whitespace-pre-wrap">
                            {translation.source_code.slice(0, 200)}
                            {translation.source_code.length > 200 && '...'}
                          </pre>
                        </div>
                      </div>
                      <div>
                        <p className="text-white/40 text-xs mb-2">Translated Code</p>
                        <div className="bg-black/30 rounded-lg p-3 max-h-32 overflow-auto">
                          <pre className="text-white/80 text-sm whitespace-pre-wrap">
                            {translation.translated_code?.slice(0, 200) || 'N/A'}
                            {(translation.translated_code?.length || 0) > 200 && '...'}
                          </pre>
                        </div>
                      </div>
                    </div>
                  </div>
                ))}

                {/* Pagination */}
                {totalPages > 1 && (
                  <div className="flex justify-center gap-2 mt-6">
                    <button
                      onClick={() => handlePageChange(currentPage - 1)}
                      disabled={currentPage === 1}
                      className="px-4 py-2 bg-white/5 text-white rounded-lg disabled:opacity-50"
                    >
                      Previous
                    </button>
                    <span className="px-4 py-2 text-white/60">
                      Page {currentPage} of {totalPages}
                    </span>
                    <button
                      onClick={() => handlePageChange(currentPage + 1)}
                      disabled={currentPage === totalPages}
                      className="px-4 py-2 bg-white/5 text-white rounded-lg disabled:opacity-50"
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
                      <div key={index} className="flex-1 flex flex-col items-center">
                        <div
                          className="w-full bg-purple-500 rounded-t"
                          style={{ height: `${height}%`, minHeight: day.count > 0 ? '8px' : '0' }}
                        />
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
          </div>
        )}
      </main>
    </div>
  );
}