export interface Organization {
  id: string;
  name: string;
  slug: string;
  owner_id: string;
  billing_email: string;
  created_at: string;
  updated_at: string;
}

export interface Member {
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

export type SettingsTab = 'general' | 'members' | 'invites' | 'danger';