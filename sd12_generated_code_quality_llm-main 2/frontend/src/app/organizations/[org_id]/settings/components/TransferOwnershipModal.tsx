import { Crown, X, Loader2 } from 'lucide-react';
import { OrganizationMember as Member } from '@/lib/api';

interface TransferOwnershipModalProps {
  isOpen: boolean;
  onClose: () => void;
  members: Member[];
  currentUserId: string;
  transferToUserId: string;
  setTransferToUserId: (id: string) => void;
  isTransferring: boolean;
  onTransfer: () => void;
}

export default function TransferOwnershipModal({
  isOpen,
  onClose,
  members,
  currentUserId,
  transferToUserId,
  setTransferToUserId,
  isTransferring,
  onTransfer
}: TransferOwnershipModalProps) {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4 z-50">
      <div className="bg-slate-900 border border-yellow-500/30 rounded-xl p-8 max-w-md w-full shadow-2xl">
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-yellow-500/20 rounded-lg">
              <Crown className="w-6 h-6 text-yellow-400" />
            </div>
            <h2 className="text-2xl font-bold text-white">Transfer Ownership</h2>
          </div>
          <button
            onClick={onClose}
            className="p-2 hover:bg-white/10 rounded-lg transition-colors"
          >
            <X className="w-5 h-5 text-white/60" />
          </button>
        </div>

        <p className="text-white/70 mb-6">
          Select a member to transfer ownership to. You will become an admin after the transfer.
        </p>

        <div className="space-y-4">
          <div>
            <label className="text-white text-sm mb-2 block font-medium">
              Transfer to
            </label>
            <select
              value={transferToUserId}
              onChange={(e) => setTransferToUserId(e.target.value)}
              className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-yellow-500"
            >
              <option value="" className="bg-slate-800">
                Select a member
              </option>
              {members
                .filter((m) => m.user_id !== currentUserId)
                .map((member) => (
                  <option key={member.id} value={member.user_id} className="bg-slate-800">
                    {member.user?.full_name || member.user?.email || member.user_id}
                  </option>
                ))}
            </select>
          </div>

          <div className="flex gap-3">
            <button
              onClick={onTransfer}
              disabled={isTransferring || !transferToUserId}
              className="flex-1 flex items-center justify-center gap-2 px-6 py-3 bg-yellow-500 hover:bg-yellow-600 text-black rounded-lg font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {isTransferring ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Transferring...
                </>
              ) : (
                <>
                  <Crown className="w-4 h-4" />
                  Transfer
                </>
              )}
            </button>
            <button
              onClick={onClose}
              className="flex-1 bg-white/10 text-white px-6 py-3 rounded-lg hover:bg-white/20 transition-colors"
            >
              Cancel
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}