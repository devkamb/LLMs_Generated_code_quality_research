'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import { useRouter, useParams } from 'next/navigation';
import { useAppStore } from '@/store/store';
import { useToast } from '@/components/Toast';
import ConfirmDialog from '@/components/ConfirmDialog';
import { FolderOpen, Plus, Settings, Trash2, Archive, ArrowLeft } from 'lucide-react';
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
  updated_at: string;
}

interface Organization {
  id: string;
  name: string;
  slug: string;
  owner_id: string;
}

interface Member {
  id: string;
  user_id: string;
  role: 'owner' | 'admin' | 'member';
}

export default function ProjectsPage() {
  const router = useRouter();
  const params = useParams();
  const orgId = params.org_id as string;
  const { isAuthenticated, token, user } = useAppStore();
  const toast = useToast();
  
  const toastRef = useRef(toast);
  
  useEffect(() => {
    toastRef.current = toast;
  }, [toast]);
  
  const [organization, setOrganization] = useState<Organization | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [userMembership, setUserMembership] = useState<Member | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [hasCheckedAuth, setHasCheckedAuth] = useState(false);
  
  // Delete confirmation state
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [projectToDelete, setProjectToDelete] = useState<{ id: string; name: string } | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);
  
  const hasFetchedRef = useRef(false);
  
  // Form state
  const [newProjectName, setNewProjectName] = useState('');
  const [newProjectDescription, setNewProjectDescription] = useState('');
  const [newProjectSourceLang, setNewProjectSourceLang] = useState('');
  const [newProjectTargetLang, setNewProjectTargetLang] = useState('');

  // Check authentication
  useEffect(() => {
    const timer = setTimeout(() => {
      setHasCheckedAuth(true);
      if (!isAuthenticated) {
        router.push('/login');
      }
    }, 100);

    return () => clearTimeout(timer);
  }, [isAuthenticated, router]);
  
  const fetchOrganization = useCallback(async () => {
    if (!token || !orgId) return;

    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/${orgId}`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok) {
        const data = await response.json();
        setOrganization(data);
      } else if (response.status === 403) {
        toastRef.current.error('You are not a member of this organization');
        router.push('/organizations');
      }
    } catch (error) {
      console.error('Failed to fetch organization:', error);
      toastRef.current.error('Failed to load organization');
    }
  }, [token, orgId, router]); 

  // Fetch current user's membership
  const fetchUserMembership = useCallback(async () => {
    if (!token || !orgId || !user?.id) return;

    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/${orgId}/members`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok) {
        const members: Member[] = await response.json();
        const currentUserMembership = members.find(m => m.user_id === user.id);
        setUserMembership(currentUserMembership || null);
      }
    } catch (error) {
      console.error('Failed to fetch membership:', error);
    }
  }, [token, orgId, user?.id]);

  // Fetch projects
  const fetchProjects = useCallback(async () => {
    if (!token || !orgId) return;

    setIsLoading(true);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/projects/org/${orgId}`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok) {
        const data = await response.json();
        setProjects(data);
      } else if (response.status === 401) {
        router.push('/login');
      }
    } catch (error) {
      console.error('Failed to fetch projects:', error);
      toastRef.current.error('Failed to load projects');
    } finally {
      setIsLoading(false);
    }
  }, [token, orgId, router]);  

  // Load data when authenticated
  useEffect(() => {
    if (hasCheckedAuth && isAuthenticated && token && orgId && !hasFetchedRef.current) {
      hasFetchedRef.current = true;
      fetchOrganization();
      fetchUserMembership();
      fetchProjects();
    }
  }, [hasCheckedAuth, isAuthenticated, token, orgId, fetchOrganization, fetchUserMembership, fetchProjects]);

  // Handle create project
  const handleCreateProject = async () => {
    if (!token || !orgId) return;

    if (!newProjectName.trim()) {
      toast.error('Project name is required');
      return;
    }

    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/projects/`, {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${token}`,
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          organization_id: orgId,
          name: newProjectName,
          description: newProjectDescription || null,
          default_source_lang: newProjectSourceLang || null,
          default_target_lang: newProjectTargetLang || null
        })
      });

      if (response.ok) {
        setShowCreateModal(false);
        setNewProjectName('');
        setNewProjectDescription('');
        setNewProjectSourceLang('');
        setNewProjectTargetLang('');
        await fetchProjects();  
        toast.success('Project created successfully!');  
      } else {
        const error = await response.json();
        toast.error(error.detail || 'Failed to create project');
      }
    } catch (error) {
      toast.error('Failed to create project');
    }
  };

  // Handle delete project 
  const handleDeleteProject = (projectId: string, projectName: string) => {
    setProjectToDelete({ id: projectId, name: projectName });
    setDeleteConfirmOpen(true);
  };

  // Handle confirmed deletion
  const handleDeleteConfirm = async () => {
    if (!token || !projectToDelete) return;

    setIsDeleting(true);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/projects/${projectToDelete.id}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok || response.status === 204) {
        toast.success('Project deleted successfully');
        setDeleteConfirmOpen(false);
        setProjectToDelete(null);
        await fetchProjects();
      } else {
        const error = await response.json();
        toast.error(error.detail || 'Failed to delete project');
      }
    } catch (error) {
      toast.error('Failed to delete project');
    } finally {
      setIsDeleting(false);
    }
  };

  const isOwner = organization?.owner_id === user?.id;
  const isAdmin = userMembership?.role === 'admin' || isOwner;
  const canCreateProject = isOwner || (isAdmin && user?.tier !== 'free');

  if (!hasCheckedAuth || !isAuthenticated) {
    return null;
  }

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <Link
                href="/organizations"
                className="p-2 hover:bg-white/10 rounded-lg transition-colors"
              >
                <ArrowLeft className="w-5 h-5 text-white" />
              </Link>
              <div>
                <h1 className="text-2xl font-bold text-white flex items-center gap-2">
                  <FolderOpen className="w-6 h-6" />
                  {organization?.name || 'Projects'}
                </h1>
                {organization && (
                  <p className="text-white/60 text-sm">@{organization.slug}</p>
                )}
              </div>
            </div>
            <Link href="/" className="text-white/80 hover:text-white">
              Back to Home
            </Link>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8">
        {/* Create Project Button */}
        <div className="mb-8">
          <button
            onClick={() => canCreateProject ? setShowCreateModal(true) : toast.error('Insufficient permissions')}
            className={`px-6 py-3 rounded-lg font-semibold flex items-center gap-2 ${
              canCreateProject
                ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white hover:shadow-lg'
                : 'bg-gray-500 text-gray-300 cursor-not-allowed'
            }`}
            disabled={!canCreateProject}
          >
            <Plus className="w-5 h-5" />
            Create Project
          </button>
        </div>

        {/* Projects Grid */}
        {isLoading ? (
          <div className="flex items-center justify-center py-20">
            <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
          </div>
        ) : projects.length === 0 ? (
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-12 text-center">
            <FolderOpen className="w-16 h-16 text-white/40 mx-auto mb-4" />
            <h3 className="text-xl font-bold text-white mb-2">No Projects Yet</h3>
            <p className="text-white/60">Create your first project to organize translations</p>
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {projects.map((project) => (
              <div
                key={project.id}
                className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 hover:bg-white/10 transition-all"
              >
                <div className="flex justify-between items-start mb-4">
                  <div className="flex-1">
                    <h3 className="text-lg font-bold text-white mb-2">{project.name}</h3>
                    {project.description && (
                      <p className="text-white/60 text-sm mb-3">{project.description}</p>
                    )}
                  </div>
                  {project.is_archived && (
                    <span className="px-2 py-1 bg-yellow-500/20 text-yellow-300 text-xs rounded">
                      Archived
                    </span>
                  )}
                </div>

                {/* Languages */}
                {(project.default_source_lang || project.default_target_lang) && (
                  <div className="mb-4 p-3 bg-white/5 rounded-lg">
                    <p className="text-white/40 text-xs mb-1">Default Migration</p>
                    <p className="text-white text-sm">
                      {project.default_source_lang || 'Any'} → {project.default_target_lang || 'Any'}
                    </p>
                  </div>
                )}

                {/* Actions */}
                <div className="flex gap-2 mt-4">
                  <Link
                    href={`/organizations/${orgId}/projects/${project.id}`}
                    className="flex-1 px-4 py-2 bg-purple-500/20 text-purple-300 rounded-lg hover:bg-purple-500/30 text-center text-sm"
                  >
                    View Translations
                  </Link>
                  {isOwner && (
                    <button
                      onClick={() => handleDeleteProject(project.id, project.name)}
                      className="px-3 py-2 bg-red-500/20 text-red-300 rounded-lg hover:bg-red-500/30"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  )}
                </div>

                {/* Metadata */}
                <div className="mt-4 pt-4 border-t border-white/10">
                  <p className="text-white/40 text-xs">
                    Created {new Date(project.created_at).toLocaleDateString()}
                  </p>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Create Project Modal */}
        {showCreateModal && (
          <div className="fixed inset-0 bg-black/50 flex items-center justify-center p-4 z-50">
            <div className="backdrop-blur-sm bg-slate-900 border border-white/10 rounded-xl p-8 max-w-md w-full">
              <h2 className="text-2xl font-bold text-white mb-4">Create Project</h2>

              <div className="space-y-4">
                <div>
                  <label className="text-white text-sm mb-2 block">Project Name *</label>
                  <input
                    type="text"
                    value={newProjectName}
                    onChange={(e) => setNewProjectName(e.target.value)}
                    className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-2"
                    placeholder="ML Model Migration"
                  />
                </div>

                <div>
                  <label className="text-white text-sm mb-2 block">Description</label>
                  <textarea
                    value={newProjectDescription}
                    onChange={(e) => setNewProjectDescription(e.target.value)}
                    className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-2"
                    placeholder="Migrate PyTorch models to JAX"
                    rows={3}
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="text-white text-sm mb-2 block">Source Framework</label>
                    <input
                      type="text"
                      value={newProjectSourceLang}
                      onChange={(e) => setNewProjectSourceLang(e.target.value)}
                      className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-2"
                      placeholder="pytorch"
                    />
                  </div>

                  <div>
                    <label className="text-white text-sm mb-2 block">Target Framework</label>
                    <input
                      type="text"
                      value={newProjectTargetLang}
                      onChange={(e) => setNewProjectTargetLang(e.target.value)}
                      className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-2"
                      placeholder="jax"
                    />
                  </div>
                </div>

                <div className="flex gap-2 mt-6">
                  <button
                    onClick={handleCreateProject}
                    className="flex-1 bg-gradient-to-r from-purple-500 to-pink-500 text-white px-6 py-2 rounded-lg font-semibold hover:shadow-lg transition-shadow"
                  >
                    Create
                  </button>
                  <button
                    onClick={() => setShowCreateModal(false)}
                    className="flex-1 bg-white/10 text-white px-6 py-2 rounded-lg hover:bg-white/20 transition-colors"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Delete Confirmation Dialog */}
      <ConfirmDialog
        isOpen={deleteConfirmOpen}
        onClose={() => {
          setDeleteConfirmOpen(false);
          setProjectToDelete(null);
        }}
        onConfirm={handleDeleteConfirm}
        title="Delete Project"
        message={`Are you sure you want to delete "${projectToDelete?.name}"? This action cannot be undone and will remove all associated data.`}
        confirmText="Delete"
        cancelText="Cancel"
        isDestructive={true}
        isLoading={isDeleting}
      />
    </div>
  );
}