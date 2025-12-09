# Repository Upload Feature

## Overview
The repository upload feature allows Pro tier users to upload entire GitHub or GitLab repositories for batch translation. The system clones the repository, discovers all code files matching the source framework, and translates them in a single operation.

## Tier Restriction
- **Pro Tier Only**: 3 repositories per day
- Free and Premium users cannot access this feature

## Backend Implementation

### Endpoint
`POST /api/v1/generate/repo`

### Request Schema
```json
{
  "repo_url": "https://github.com/username/repo",
  "target_framework": "jax",
  "source_framework": "pytorch"
}
```

### Response Schema
```json
{
  "results": [...],  // Array of FileTranslationResult
  "total_files": 15,
  "successful": 14,
  "failed": 1,
  "target_framework": "jax",
  "source_framework": "pytorch",
  "repo_url": "https://github.com/username/repo"
}
```

### Implementation Details

#### File: `/backend/src/api/endpoints/generate.py`
- Added `clone_repository()` function using subprocess git clone
- Added `find_code_files()` for recursive file discovery
- Added `validate_repo_url()` to check GitHub/GitLab URLs
- Added `FRAMEWORK_EXTENSIONS` mapping for file filtering

#### Clone Strategy
- Uses `git clone --depth 1` for shallow cloning
- 60-second timeout to prevent hanging
- Clones to temporary directory (cleaned up after)
- Skips common directories: `.git`, `node_modules`, `__pycache__`, `venv`, `dist`, `build`, `.next`, `target`

#### Limits
- Maximum 100 files per repository
- Only public repositories (no authentication yet)
- File extensions must match framework

#### Error Handling
- Invalid URL format
- Git clone failures
- Timeout after 60 seconds
- No matching files found
- Too many files (>100)
- Translation errors per file

### Rate Limiting
- Pro tier: 3 repos/day
- Counter: `repo_translations_today`
- Reset: Midnight UTC
- Enforced by `check_and_update_rate_limit(current_user, db, "repo")`

## Frontend Implementation

### UI Components
1. **Upload Mode Button**: "📦 Upload Repository" (locked for non-Pro users)
2. **Framework Selector**: Choose source → target framework
3. **URL Input**: Enter GitHub/GitLab repository URL
4. **Translate Button**: Starts repository cloning and translation
5. **Rate Limit Display**: Shows repos used today

### File: `/frontend/src/app/page.tsx`
- Added `uploadMode: 'repo'` state
- Added `repoUrl` state for URL input
- Added `handleRepoTranslate()` function
- Repository upload UI section with URL input
- Gradient styling: yellow-to-orange for Pro tier

### File: `/frontend/src/lib/api.ts`
- Added `RepoUploadRequest` interface
- Added `RepoTranslationResponse` interface
- Added `translateRepo()` API function

## Supported Platforms
- ✅ GitHub (github.com)
- ✅ GitLab (gitlab.com)
- ❌ Bitbucket (not yet supported)
- ❌ Private repositories (not yet supported)

## Framework Extensions
```typescript
FRAMEWORK_EXTENSIONS = {
  "jax": [".py"],
  "pytorch": [".py"],
  "tensorflow": [".py"],
  "keras": [".py"],
  "scikit-learn": [".py"],
  "react": [".js", ".jsx", ".ts", ".tsx"],
  "vue": [".js", ".vue", ".ts"],
  "angular": [".js", ".ts"],
  "django": [".py"],
  "flask": [".py"],
  "fastapi": [".py"],
  "express": [".js", ".ts"],
  "spring": [".java"],
  "dotnet": [".cs"],
  "ruby": [".rb"],
  "go": [".go"],
  "rust": [".rs"],
}
```

## Testing

### Prerequisites
- Pro tier account (test@gmail.com upgraded to pro)
- Git installed on backend server
- Public repository URL

### Test Cases
1. **Valid GitHub Repo**: https://github.com/username/small-pytorch-project
2. **Valid GitLab Repo**: https://gitlab.com/username/small-project
3. **Invalid URL**: Should return 400 error
4. **Private Repo**: Should fail at git clone
5. **Empty Repo**: Should return "No code files found"
6. **Large Repo (>100 files)**: Should return 400 error
7. **Rate Limit**: 4th upload in same day should return 403

### Manual Testing Steps
1. Log in as Pro user
2. Click "📦 Upload Repository"
3. Select PyTorch → JAX
4. Enter: `https://github.com/pytorch/examples` (small examples repo)
5. Click "Translate Repository to JAX"
6. Wait for cloning and translation
7. Verify results display correctly
8. Check rate limit counter increments

## Production Considerations

### Performance
- Shallow clone reduces bandwidth
- 100 file limit prevents overload
- Temporary directory cleanup prevents disk fill
- Timeout prevents hanging processes

### Security
- URL validation prevents command injection
- No shell=True in subprocess calls
- Public repos only (no credentials)
- Temporary directory uses secure mkdtemp

### Future Enhancements
1. **Private Repository Support**
   - OAuth GitHub/GitLab integration
   - Personal access token support
   - SSH key authentication

2. **Advanced Filtering**
   - .gitignore respect
   - Custom file patterns
   - Exclude/include paths

3. **Progress Tracking**
   - WebSocket for real-time progress
   - File count preview before translation
   - Cancel operation support

4. **Repository History**
   - Save repository metadata
   - Link to batch translation history
   - Re-translate updated repos

5. **Enterprise Features**
   - Private registry support
   - Self-hosted GitLab
   - Bitbucket integration
   - GitHub Enterprise

## Database Schema
Uses existing Translation model with:
- `batch_id`: Groups all files from same repo
- `params.repo_url`: Repository URL
- `params.path`: File path within repo
- `params.batch`: true

## Deployment
No additional dependencies required:
- Uses subprocess for git (must be installed on server)
- No GitPython or other libraries needed
- Works with existing Docker setup

## Files Changed
1. `/backend/src/api/endpoints/generate.py` - Added endpoint and helpers
2. `/backend/src/models/schemas.py` - Added RepoUploadRequest and RepoTranslationResponse
3. `/frontend/src/app/page.tsx` - Added UI and handler
4. `/frontend/src/lib/api.ts` - Added API types and function

## Git Branch
- Branch: `feature/repo-upload`
- Based on: `feature/user-tier-system`
- Commits: 1 commit (70347e97)
- Status: Pushed to remote
- Next: Create MR !49

## Related Documentation
- [FR_NFR.md](FR_NFR.md) - Tier system functional requirements
- [DATABASE.md](../backend/DATABASE.md) - Database schema details
- [Rate Limiting](../backend/src/core/rate_limit.py) - Rate limit implementation
