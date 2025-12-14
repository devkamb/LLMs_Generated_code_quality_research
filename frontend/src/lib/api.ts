const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "https://code-translation-api-283805296028.us-central1.run.app/api/v1";

export interface TranslateRequest {
  code: string;
  source_framework: string | null;
  target_framework: string;
  project_id?: string; 
}

export interface TranslateResponse {
  generated_code: string;
  source_framework: string | null;
  target_framework: string;
  model: string;
  temperature: number;
}

// New OpenAI Generate endpoint types
export interface GenerateRequest {
  code: string;
  target_framework: string;
  source_framework?: string;
}

export interface GenerateResponse {
  generated_code: string;
  target_framework: string;
  source_framework?: string;
  model: string;
  temperature: number;
}

// Batch file translation types
export interface FileTranslationItem {
  filename: string;
  content: string;
  path: string;
}

export interface BatchTranslationRequest {
  files: FileTranslationItem[];
  target_framework: string;
  source_framework?: string;
  project_id?: string;
}

export interface FileTranslationResult {
  filename: string;
  path: string;
  original_content: string;
  translated_content: string;
  success: boolean;
  error_message?: string;
  model: string;
  temperature: number;
}

export interface BatchTranslationResponse {
  results: FileTranslationResult[];
  total_files: number;
  successful: number;
  failed: number;
  target_framework: string;
  source_framework?: string;
}

// Repository upload types
export interface RepoUploadRequest {
  repo_url: string;
  target_framework: string;
  source_framework?: string;
  project_id?: string;
}

export interface RepoTranslationResponse {
  results: FileTranslationResult[];
  total_files: number;
  successful: number;
  failed: number;
  target_framework: string;
  source_framework?: string;
  repo_url: string;
}

export interface LoginRequest {
  username: string;
  password: string;
}

export interface RegisterRequest {
  email: string;
  password: string;
  full_name?: string;
  tier?: string;  // For testing: 'free', 'premium', or 'pro'
}

export interface Token {
  access_token: string;
  token_type: string;
}

export interface User {
  id: string;
  email: string;
  full_name: string | null;
  is_active: boolean;
  tier: string;
  translations_today: number;
  folder_translations_today: number;
  repo_translations_today: number;
  created_at: string;
  updated_at: string;
}

export const translateCode = async (req: TranslateRequest, token: string): Promise<TranslateResponse> => {
  const response = await fetch(`${API_BASE_URL}/generate/`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify(req),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to translate code");
  }
  return response.json();
};

export const translateBatch = async (req: BatchTranslationRequest, token: string): Promise<BatchTranslationResponse> => {
  const response = await fetch(`${API_BASE_URL}/generate/batch`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify(req),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to translate files");
  }
  return response.json();
};

export const translateRepo = async (req: RepoUploadRequest, token: string): Promise<RepoTranslationResponse> => {
  const response = await fetch(`${API_BASE_URL}/generate/repo`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify(req),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    
    // Handle structured error response
    if (errorData.detail) {
      if (typeof errorData.detail === 'object') {
        // Extract message from structured error
        const message = errorData.detail.message || errorData.detail.error || 'Failed to translate repository';
        throw new Error(message);
      } else if (typeof errorData.detail === 'string') {
        throw new Error(errorData.detail);
      }
    }
    
    throw new Error("Failed to translate repository");
  }
  return response.json();
};

export const loginUser = async (credentials: LoginRequest): Promise<Token> => {
  const formData = new URLSearchParams({
    username: credentials.username,
    password: credentials.password,
  });
  const response = await fetch(`${API_BASE_URL}/auth/login`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
      },
      body: formData,
    }
  );
  if (!response.ok) {
    // try to extract backend error
    try {
      const body = await response.json();
      if (body?.detail) {
        throw new Error(typeof body.detail === 'string' ? body.detail : 'Login failed');
      }
    } catch {
      /* ignore parsing failure */
    }
    throw new Error("Failed to login");
  }
  return response.json();
};

export const registerUser = async (userInfo: RegisterRequest): Promise<unknown> => {
  const response = await fetch(`${API_BASE_URL}/users/register`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(userInfo),
    }
  );
  if (!response.ok) {
    // Attempt to extract FastAPI validation error details
    try {
      const errBody = await response.json();
      console.error('Registration error response:', errBody); // Add logging
      if (errBody?.detail) {
        if (Array.isArray(errBody.detail)) {
          // Pydantic validation errors array
            const messages = errBody.detail.map((d: Record<string, unknown>) => {
              const loc = Array.isArray(d.loc) ? d.loc.join('.') : d.loc;
              return `${loc}: ${d.msg}`;
            }).join('\n');
            throw new Error(messages);
        } else if (typeof errBody.detail === 'string') {
          throw new Error(errBody.detail);
        }
      }
      // If no detail field, throw with status info
      throw new Error(`Registration failed: ${response.status} ${response.statusText}`);
    } catch (e) {
      if (e instanceof Error && e.message.startsWith('Registration failed:')) {
        throw e; // Re-throw our formatted error
      }
      // If JSON parsing failed, create error with status info
      const msg = `Registration failed: ${response.status} ${response.statusText}`;
      throw new Error(msg);
    }
  }
  return response.json();
};

export const getUserProfile = async (token: string): Promise<User> => {
  const response = await fetch(`${API_BASE_URL}/users/me`,
    {
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    throw new Error("Failed to fetch user profile");
  }
  return response.json();
};

export interface Translation {
  id: string;
  source_code: string;
  source_lang: string | null;
  target_lang: string;
  translated_code: string | null;
  model_used: string | null;
  status: string;
  created_at: string;
  run_id: string | null;
  duration_ms: number | null;
  batch_id: string | null;
  params: any;
  error_message?: string | null; // Add this line
}

export interface BatchDetails {
  batch_id: string;
  total_files: number;
  successful: number;
  failed: number;
  translations: Translation[];
}

export interface TranslationHistoryResponse {
  translations: Translation[];
  total: number;
  page: number;
  per_page: number;
}

export const getTranslationHistory = async (token: string, page: number = 1, per_page: number = 10): Promise<TranslationHistoryResponse> => {
  const response = await fetch(`${API_BASE_URL}/translations/?page=${page}&per_page=${per_page}`,
    {
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    throw new Error("Failed to fetch translation history");
  }
  return response.json();
};

export const getBatchDetails = async (token: string, batchId: string): Promise<BatchDetails> => {
  const response = await fetch(`${API_BASE_URL}/translations/batch/${batchId}`,
    {
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    throw new Error("Failed to fetch batch details");
  }
  return response.json();
};

export const deleteTranslation = async (token: string, translationId: string): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/translations/${translationId}`,
    {
      method: "DELETE",
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to delete translation");
  }
};

export const deleteAllTranslations = async (token: string): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/translations/`,
    {
      method: "DELETE",
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to delete all translations");
  }
};

export interface UpdateUserRequest {
  full_name?: string;
  email?: string;
}

export const updateUserProfile = async (token: string, updates: UpdateUserRequest): Promise<User> => {
  const response = await fetch(`${API_BASE_URL}/users/me`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify(updates),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to update profile");
  }
  return response.json();
};

export const updateUserTier = async (token: string, tier: string): Promise<User> => {
  const response = await fetch(`${API_BASE_URL}/users/me/tier`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify({ tier }),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to update tier");
  }
  return response.json();
};

export const requestPasswordReset = async (email: string): Promise<{ message: string }> => {
  const response = await fetch(`${API_BASE_URL}/auth/request-password-reset`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ email }),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to request password reset");
  }
  return response.json();
};

export const verifyResetPin = async (email: string, pin: string): Promise<{ reset_token: string; message: string }> => {
  const response = await fetch(`${API_BASE_URL}/auth/verify-reset-pin`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ email, pin }),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Invalid or expired PIN");
  }
  return response.json();
};

export interface ResetPasswordRequest {
  reset_token: string;
  new_password: string;
}

export const resetPassword = async (data: ResetPasswordRequest): Promise<{ message: string }> => {
  const response = await fetch(`${API_BASE_URL}/auth/reset-password`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(data),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to reset password");
  }
  return response.json();
};

export interface TranslationStats {
  total_translations: number;
  completed: number;
  failed: number;
  success_rate: number;
  total_duration_ms: number;
  avg_duration_ms: number;
}

export const getTranslationStats = async (token: string): Promise<TranslationStats> => {
  const response = await fetch(`${API_BASE_URL}/translations/stats`,
    {
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    throw new Error("Failed to fetch translation statistics");
  }
  return response.json();
};

export interface ResourceLimit {
  limit: number | null;
  used: number;
  remaining: number | null;
  reset_at: string;
  enabled?: boolean;
}

export interface RateLimitInfo {
  tier: string;
  file: ResourceLimit;
  folder: ResourceLimit;
  repo: ResourceLimit;
}

export const getRateLimitInfo = async (token: string): Promise<RateLimitInfo> => {
  const response = await fetch(`${API_BASE_URL}/users/me/rate-limit`,
    {
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    throw new Error("Failed to fetch rate limit info");
  }
  return response.json();
};

export const deleteUserAccount = async (token: string): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/users/me`,
    {
      method: "DELETE",
      headers: {
        "Authorization": `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to delete account");
  }
};

export interface SendTranslationEmailRequest {
  user_email: string;
  source_framework: string | null;
  target_framework: string;
  success: boolean;
  file_count?: number;
}

export const sendTranslationEmail = async (token: string, emailData: SendTranslationEmailRequest): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/notifications/translation-complete`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify(emailData),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    // Don't throw error - email notification is non-critical
    console.error("Failed to send notification email:", errorData.detail || "Unknown error");
  }
};

// Project Translation Types
export interface ProjectTranslation {
  id: string;
  user_id: string;
  project_id: string;
  source_code: string;
  source_lang: string | null;
  target_lang: string;
  translated_code: string | null;
  model_used: string | null;
  status: string;
  created_at: string;
  duration_ms: number | null;
}

export interface ProjectTranslationsResponse {
  translations: ProjectTranslation[];
  total: number;
  page: number;
  per_page: number;
}

export interface ProjectStats {
  total_translations: number;
  completed: number;
  failed: number;
  success_rate: number;
  total_duration_ms: number;
  avg_duration_ms: number;
  source_frameworks: Record<string, number>;
  target_frameworks: Record<string, number>;
  recent_activity: Array<{ date: string; count: number }>;
  top_contributors: Array<{ user_name: string; translation_count: number }>; // Add this
}

// Project Translation API Functions
export const getProjectTranslations = async (
  token: string,
  projectId: string,
  page: number = 1,
  perPage: number = 20
): Promise<ProjectTranslationsResponse> => {
  const response = await fetch(
    `${API_BASE_URL}/projects/${projectId}/translations?page=${page}&per_page=${perPage}`,
    {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch project translations");
  }
  return response.json();
};

export const getProjectStats = async (
  token: string,
  projectId: string
): Promise<ProjectStats> => {
  const response = await fetch(
    `${API_BASE_URL}/projects/${projectId}/stats`,
    {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch project stats");
  }
  return response.json();
};

export const assignTranslationToProject = async (
  token: string,
  translationId: string,
  projectId: string
): Promise<Translation> => {
  const response = await fetch(
    `${API_BASE_URL}/translations/${translationId}/assign`,
    {
      method: "PATCH",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ project_id: projectId }),
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to assign translation");
  }
  return response.json();
};

export const unassignTranslationFromProject = async (
  token: string,
  translationId: string
): Promise<Translation> => {
  const response = await fetch(
    `${API_BASE_URL}/translations/${translationId}/unassign`,
    {
      method: "PATCH",
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to unassign translation");
  }
  return response.json();
};

export const createTranslationRecord = async (
  token: string,
  data: {
    source_code: string;
    source_lang: string | null;
    target_lang: string;
    translated_code: string;
    model_used: string;
    temperature: number;
    duration_ms: number;
    project_id?: string;
    status?: string;
  }
): Promise<Translation> => {
  const response = await fetch(`${API_BASE_URL}/translations/addTranslation`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(data),
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to save translation");
  }
  return response.json();
};

// Organization types - ensure exact match with backend
export interface Organization {
  id: string;
  name: string;
  slug: string;
  owner_id: string;
  billing_email: string | null;  // Allow null since backend might return null
  created_at: string;
  updated_at: string;
}

export interface CreateOrganizationRequest {
  name: string;
  slug: string;
  billing_email?: string;
}

export interface UpdateOrganizationRequest {
  name?: string;
  slug?: string;
  billing_email?: string | null;
}

export interface OrganizationMember {
  id: string;
  user_id: string;
  organization_id: string;
  role: 'owner' | 'admin' | 'member';
  invited_at: string;
  accepted_at: string | null;
  created_at?: string;
  user?: {
    id: string;
    email: string;
    full_name: string | null;
  };
}

export interface InviteMemberRequest {
  email: string;
  role: 'admin' | 'member';
}

export interface UpdateMemberRoleRequest {
  role: 'admin' | 'member';
}

export interface InviteLink {
  id: string;
  code: string;
  organization_id: string;
  created_by: string;
  expires_at: string | null;
  max_uses: number | null;
  uses: number;
  created_at: string;
}

export interface CreateInviteLinkRequest {
  role: 'admin' | 'member';
  max_uses?: number;
  expires_in_days?: number;
}

export interface TransferOwnershipRequest {
  new_owner_id: string;
}

export type SettingsTab = 'general' | 'members' | 'invites' | 'danger';

// Organization API Functions
export const getOrganizations = async (token: string): Promise<Organization[]> => {
  const response = await fetch(`${API_BASE_URL}/organizations/`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch organizations");
  }
  return response.json();
};

export const getOrganization = async (token: string, orgId: string): Promise<Organization> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch organization");
  }
  return response.json();
};

export const createOrganization = async (
  token: string,
  data: CreateOrganizationRequest
): Promise<Organization> => {
  const response = await fetch(`${API_BASE_URL}/organizations/`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to create organization");
  }
  return response.json();
};

export const updateOrganization = async (
  token: string,
  orgId: string,
  data: UpdateOrganizationRequest
): Promise<Organization> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}`, {
    method: "PATCH",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to update organization");
  }
  return response.json();
};

export const deleteOrganization = async (token: string, orgId: string): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok && response.status !== 204) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to delete organization");
  }
};

export const getOrganizationMembers = async (
  token: string,
  orgId: string
): Promise<OrganizationMember[]> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/members`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok) {
    throw new Error("Failed to fetch organization members");
  }
  return response.json();
};

export const inviteMember = async (
  token: string,
  orgId: string,
  data: InviteMemberRequest
): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/invites`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to invite member");
  }
};

export const updateMemberRole = async (
  token: string,
  orgId: string,
  memberId: string,
  data: UpdateMemberRoleRequest
): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/members/${memberId}`, {
    method: "PATCH",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to update member role");
  }
};

export const removeMember = async (
  token: string,
  orgId: string,
  memberId: string
): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/members/${memberId}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok && response.status !== 204) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to remove member");
  }
};

export const getInviteLinks = async (token: string, orgId: string): Promise<InviteLink[]> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/invites`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok) {
    throw new Error("Failed to fetch invite links");
  }
  return response.json();
};

export const createInviteLink = async (
  token: string,
  orgId: string,
  data: CreateInviteLinkRequest
): Promise<InviteLink> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/invite-links`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to create invite link");
  }
  return response.json();
};

export const deleteInviteLink = async (
  token: string,
  orgId: string,
  inviteId: string
): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/invite-links/${inviteId}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok && response.status !== 204) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to delete invite link");
  }
};

export const transferOwnership = async (
  token: string,
  orgId: string,
  data: TransferOwnershipRequest
): Promise<Organization> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/transfer`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to transfer ownership");
  }
  return response.json();
};

// Get pending invites for organization
export const getPendingInvites = async (token: string, orgId: string): Promise<InviteLink[]> => {
  const response = await fetch(`${API_BASE_URL}/organizations/${orgId}/invites`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok) {
    throw new Error("Failed to fetch pending invites");
  }
  return response.json();
};

// Project types
export interface Project {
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

export interface CreateProjectRequest {
  organization_id: string;
  name: string;
  description?: string | null;
  default_source_lang?: string | null;
  default_target_lang?: string | null;
}

export interface UpdateProjectRequest {
  name?: string;
  description?: string | null;
  default_source_lang?: string | null;
  default_target_lang?: string | null;
  is_archived?: boolean;
}

// Project API Functions
export const getOrganizationProjects = async (
  token: string,
  orgId: string,
  includeArchived: boolean = false
): Promise<Project[]> => {
  const response = await fetch(
    `${API_BASE_URL}/projects/org/${orgId}?include_archived=${includeArchived}`,
    {
      headers: { Authorization: `Bearer ${token}` }
    }
  );
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch projects");
  }
  return response.json();
};

export const getProject = async (token: string, projectId: string): Promise<Project> => {
  const response = await fetch(`${API_BASE_URL}/projects/${projectId}`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch project");
  }
  return response.json();
};

export const createProject = async (
  token: string,
  data: CreateProjectRequest
): Promise<Project> => {
  const response = await fetch(`${API_BASE_URL}/projects/`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to create project");
  }
  return response.json();
};

export const updateProject = async (
  token: string,
  projectId: string,
  data: UpdateProjectRequest
): Promise<Project> => {
  const response = await fetch(`${API_BASE_URL}/projects/${projectId}`, {
    method: "PATCH",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to update project");
  }
  return response.json();
};

export const deleteProject = async (token: string, projectId: string): Promise<void> => {
  const response = await fetch(`${API_BASE_URL}/projects/${projectId}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` }
  });
  if (!response.ok && response.status !== 204) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to delete project");
  }
};