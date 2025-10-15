# Quick Start Guide - Iowa State University Code Translator

## 🚀 Option 1: Run Frontend Only (UI Testing)

If you just want to see the new UI design without backend:

```bash
cd frontend
npm install
npm run dev
```

Visit: http://localhost:3000

**Note:** Login/Register won't work without the backend, but you can see the beautiful UI design!

---

## 🔧 Option 2: Full Stack (Frontend + Backend)

### Step 1: Set Up Database

You need MySQL running. Choose one:

#### Option A: Docker (Easiest)
```bash
docker run -d \
  --name code-translator-db \
  -e MYSQL_ROOT_PASSWORD=password123 \
  -e MYSQL_DATABASE=code_translator \
  -p 3306:3306 \
  mysql:8.0
```

#### Option B: Local MySQL
```bash
# Install MySQL
brew install mysql
brew services start mysql

# Create database
mysql -u root -p
CREATE DATABASE code_translator;
exit;
```

### Step 2: Configure Backend

```bash
cd backend

# Copy the example env file
cp .env.example .env

# Edit .env with your settings:
# DATABASE_URL=mysql+pymysql://root:password123@localhost:3306/code_translator
# SECRET_KEY=your-secret-key-here
# OPENAI_API_KEY=sk-your-key (optional for now)
```

### Step 3: Install Backend Dependencies

```bash
# Make sure you're in backend/
pip install -r requirements.txt
```

### Step 4: Run Database Migrations

```bash
# Still in backend/
alembic upgrade head
```

You should see:
```
INFO  [alembic.runtime.migration] Running upgrade -> e7846b764fa8, Initial migration
```

### Step 5: Start Backend Server

```bash
# Still in backend/
uvicorn src.main:app --reload
```

Backend will run on: http://localhost:8000

### Step 6: Start Frontend

```bash
# In a new terminal
cd frontend
npm install  # If you haven't already
npm run dev
```

Frontend will run on: http://localhost:3000

---

## 👤 Creating Your First User

### Option A: Use the UI
1. Go to http://localhost:3000
2. You'll be redirected to login
3. Click "Sign up" at the bottom
4. Fill in:
   - Full Name: Your Name
   - Email: your@email.com
   - Password: your_password
5. Click "Create Account"
6. Go back to login and sign in!

### Option B: Use Python Script

Create `backend/create_user.py`:

```python
from src.models.database import create_database_engine, User, Base
from src.core.security import get_password_hash
from sqlalchemy.orm import sessionmaker

engine = create_database_engine()
Session = sessionmaker(bind=engine)
db = Session()

# Create a user
user = User(
    email="test@iastate.edu",
    hashed_password=get_password_hash("password123"),
    full_name="Test User"
)
db.add(user)
db.commit()
print(f"Created user: {user.email}")
db.close()
```

Run it:
```bash
cd backend
python create_user.py
```

---

## 🧪 Testing

### Test Backend API
```bash
# Health check
curl http://localhost:8000/health

# Register a user
curl -X POST http://localhost:8000/api/v1/users/register \
  -H "Content-Type: application/json" \
  -d '{"email":"test@test.com","password":"test123","full_name":"Test User"}'
```

### Test Frontend
1. Open http://localhost:3000
2. Should redirect to login
3. Click "Sign up"
4. Create account
5. Login
6. See the beautiful main page! 🎨

---

## 🎨 What's New

### Updated Design
- ✨ Gradient backgrounds (slate → purple)
- 💎 Glassmorphism effects
- 🎯 Modern icons from lucide-react
- 📱 Fully responsive
- 🎨 Beautiful animations

### Updated Branding
- ✅ Changed from "Columbia University" to "Iowa State University"
- ✅ All footer text updated

---

## ❓ Troubleshooting

### "Cannot find module 'react'" errors in VS Code
- Run: `npm install` in the frontend folder
- Restart TypeScript server: Cmd+Shift+P → "TypeScript: Restart TS Server"

### "next: command not found"
- You need to run `npm install` first

### "Failed to register" error
- Check if backend is running on http://localhost:8000
- Check if database is running and migrations are complete
- Check browser console (F12) for detailed error

### Can't connect to database
- Verify MySQL is running: `mysql -u root -p`
- Check your DATABASE_URL in `.env`
- Test connection: `mysql -u root -p code_translator`

### Port already in use
- Backend (8000): `lsof -ti:8000 | xargs kill -9`
- Frontend (3000): `lsof -ti:3000 | xargs kill -9`

---

## 📁 Project Structure

```
frontend/
  src/
    app/
      page.tsx          # Main editor page ✨ UPDATED
      login/page.tsx    # Login page ✨ UPDATED
      register/page.tsx # Register page ✨ UPDATED
      results/page.tsx  # Results page ✨ UPDATED
    lib/
      api.ts           # API calls to backend
    store/
      store.ts         # Zustand state management

backend/
  src/
    main.py            # FastAPI app
    api/endpoints/
      auth.py          # Login endpoint
      users.py         # Register & profile endpoints
    models/
      database.py      # User & Translation models
  migrations/
    versions/
      initial_migration.py  # Creates tables ✨ UPDATED
```

---

## 🎯 Next Steps

1. ✅ UI is complete and updated
2. ✅ Backend migrations are ready
3. ⏳ Set up database
4. ⏳ Start backend server
5. ⏳ Create your first user
6. 🎉 Enjoy the app!

---

**Iowa State University - Senior Design Project**
