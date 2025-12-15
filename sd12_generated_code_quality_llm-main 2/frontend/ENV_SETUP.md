# Environment Variables Setup Guide

## Quick Start

1. Copy the example environment file:
   ```bash
   cp .env.example .env.local
   ```

2. Edit `.env.local` with your configuration
3. Restart the development server

## Available Environment Variables

### Required Variables

#### `NEXT_PUBLIC_API_URL`
- **Description**: Base URL for the backend API
- **Development**: `http://localhost:8000/api/v1`
- **Production**: `https://api.yourapp.com/api/v1`
- **Default**: `http://localhost:8000/api/v1`

### Optional Variables

#### `NEXT_PUBLIC_API_TIMEOUT`
- **Description**: Timeout for API requests in milliseconds
- **Default**: `30000` (30 seconds)
- **Example**: `60000` for 60 seconds

## Environment-Specific Configurations

### Local Development
```bash
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
NEXT_PUBLIC_API_TIMEOUT=30000
```

### Production
```bash
NEXT_PUBLIC_API_URL=https://api.yourapp.com/api/v1
NEXT_PUBLIC_API_TIMEOUT=30000
```

### Staging
```bash
NEXT_PUBLIC_API_URL=https://staging-api.yourapp.com/api/v1
NEXT_PUBLIC_API_TIMEOUT=30000
```

## Deployment

### Vercel
Set environment variables in the Vercel dashboard:
1. Go to your project settings
2. Navigate to "Environment Variables"
3. Add each variable for Production, Preview, and Development environments

### Other Platforms
Most hosting platforms (Netlify, Railway, etc.) provide environment variable configuration through their dashboards.

## Important Notes

⚠️ **Security:**
- Never commit `.env.local` to version control
- `.env.example` should only contain example values, not real secrets
- Only variables prefixed with `NEXT_PUBLIC_` are exposed to the browser

📝 **Naming Convention:**
- All frontend environment variables must start with `NEXT_PUBLIC_`
- This is a Next.js requirement for client-side accessibility

🔄 **Changes:**
- After changing environment variables, restart the dev server
- In production, redeploy for changes to take effect

## Troubleshooting

**Q: My environment variables aren't working**
- Make sure the variable name starts with `NEXT_PUBLIC_`
- Restart the dev server after making changes
- Check that `.env.local` exists and is in the `frontend/` directory

**Q: I'm getting connection errors**
- Verify the backend is running on the URL specified in `NEXT_PUBLIC_API_URL`
- Check for typos in the URL (common: missing `/api/v1` suffix)
- Ensure there's no trailing slash in the URL

**Q: Different team member has different backend port**
- Each team member can create their own `.env.local`
- This file is git-ignored so everyone can have their own configuration

## Future Variables (Planned)

These will be added as features are implemented:

```bash
# Feature Flags
NEXT_PUBLIC_ENABLE_TRANSLATION_HISTORY=true
NEXT_PUBLIC_ENABLE_BATCH_TRANSLATION=false

# Limits
NEXT_PUBLIC_MAX_CODE_LENGTH=50000
NEXT_PUBLIC_MAX_FILE_SIZE=10485760

# Analytics (production only)
NEXT_PUBLIC_GA_ID=G-XXXXXXXXXX
```
