# Code Translation Application

A full-stack web application that translates code between different programming languages using AI. Built with Next.js frontend and a robust backend API.

## 🚀 Features

- **Multi-language Code Translation** - Convert code between Python, JavaScript, Java, C++, and more
- **Real-time Syntax Highlighting** - Monaco Editor integration with language-specific highlighting
- **User Authentication** - Secure JWT-based auth with password reset functionality
- **Translation History** - Track and manage your previous translations
- **Copy to Clipboard** - Easy code copying with one-click functionality
- **Responsive Design** - Works seamlessly on desktop and mobile devices
- **Error Handling** - Comprehensive error boundaries and user feedback

## 🛠️ Tech Stack

### Frontend
- **Framework**: Next.js 14 with App Router
- **Language**: TypeScript
- **Styling**: Tailwind CSS
- **State Management**: Zustand
- **UI Components**: Radix UI + Custom components
- **Code Editor**: Monaco Editor
- **Form Handling**: React Hook Form + Zod validation
- **Icons**: Lucide React

### Backend
- **Runtime**: Node.js
- **Database**: PostgreSQL
- **Authentication**: JWT tokens
- **API**: RESTful endpoints
- **Cloud**: Google Cloud Run

## 📦 Installation

### Prerequisites
- Node.js 18+
- Docker (for containerized deployment)
- npm or yarn

### Local Development

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd sd12_generated_code_quality_llm
   ```

2. **Install frontend dependencies**
   ```bash
   cd frontend
   npm install
   ```

3. **Set up environment variables**
   ```bash
   # Create .env.local in frontend directory
   NEXT_PUBLIC_API_URL=http://localhost:3001/api/v1
   ```

4. **Start the development server**
   ```bash
   npm run dev
   ```

5. **Access the application**
   - Frontend: http://localhost:3000
   - API: http://localhost:3001

## 🐳 Docker Deployment

### Build and run with Docker

```bash
# Build the frontend image
cd frontend
docker build -t code-translator-frontend .

# Run the container
docker run -p 8080:8080 code-translator-frontend
```

### Environment Variables

```bash
# Production environment
NODE_ENV=production
PORT=8080
NEXT_PUBLIC_API_URL=https://your-api-url.com/api/v1
NEXT_TELEMETRY_DISABLED=1
```

## 🏗️ Project Structure

```
frontend/
├── src/
│   ├── app/                 # Next.js App Router pages
│   │   ├── page.tsx        # Home page with code editor
│   │   ├── login/          # Authentication pages
│   │   ├── profile/        # User profile
│   │   └── history/        # Translation history
│   ├── components/         # Reusable React components
│   │   ├── ui/            # Base UI components
│   │   ├── CodeEditor.tsx # Monaco editor wrapper
│   │   ├── TranslationResult.tsx
│   │   └── Toast.tsx      # Notification system
│   ├── store/             # Zustand state management
│   └── types/             # TypeScript type definitions
├── public/                # Static assets
├── Dockerfile            # Container configuration
└── package.json
```

## 🎯 Key Components

### Authentication Flow
- **Login/Register** - User account management
- **Password Reset** - Email-based password recovery with PIN verification
- **Protected Routes** - Secure access to user-specific features

### Code Translation
- **CodeEditor** - Monaco-based editor with syntax highlighting
- **Language Selection** - Support for multiple programming languages
- **TranslationResult** - Formatted output with copy functionality
- **History Management** - Save and retrieve previous translations

### UI Components
- **Toast Notifications** - User feedback system
- **Error Boundaries** - Graceful error handling
- **Responsive Design** - Mobile-first approach
- **Accessibility** - WCAG compliant components

## 🔧 Development

### Available Scripts

```bash
npm run dev          # Start development server
npm run build        # Build for production
npm run start        # Start production server
npm run lint         # Run ESLint
npm run type-check   # TypeScript type checking
```

### Code Quality
- **TypeScript** for type safety
- **ESLint** for code linting
- **Prettier** for code formatting
- **Zod** for runtime validation

## 🚀 Deployment

### Cloud Run Deployment

1. **Build and push to Google Container Registry**
   ```bash
   docker build -t gcr.io/YOUR_PROJECT/code-translator .
   docker push gcr.io/YOUR_PROJECT/code-translator
   ```

2. **Deploy to Cloud Run**
   ```bash
   gcloud run deploy code-translator \
     --image gcr.io/YOUR_PROJECT/code-translator \
     --port 8080 \
     --region us-central1
   ```

### Environment Configuration
- Set `NEXT_PUBLIC_API_URL` to your backend API endpoint
- Configure proper CORS settings for your domain
- Ensure SSL certificates for production

## 📱 Usage

1. **Create an Account** - Register with email and password
2. **Write Code** - Use the Monaco editor to input your source code
3. **Select Languages** - Choose source and target programming languages
4. **Translate** - Click translate to convert your code
5. **Copy Results** - Use the copy button to grab translated code
6. **View History** - Access your previous translations in the history page

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🐛 Issues & Support

If you encounter any issues or have questions:
1. Check the [Issues](https://github.com/your-repo/issues) page
2. Create a new issue with detailed description
3. Include steps to reproduce the problem

## 🔮 Future Enhancements

- [ ] Support for more programming languages
- [ ] Code quality analysis and suggestions
- [ ] Collaborative translation features
- [ ] API rate limiting and usage analytics
- [ ] Dark/light theme toggle
- [ ] Offline code translation capabilities