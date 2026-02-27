# 🚀 Deployment Guide: Toxic Comment Classifier

This guide explained how to deploy your application to any site using Docker or Cloud Hosting services.

## 🐳 Option 1: Docker (Portability anywhere)
Use Docker to package your app into a "container" that runs identically on any machine.

1.  **Build the Image**:
    ```bash
    docker build -t toxic-classifier .
    ```
2.  **Run the Container**:
    ```bash
    docker run -p 8080:8080 toxic-classifier
    ```
3.  **Access the App**: Navigate to `http://localhost:8080`.

---

## ☁️ Option 2: Render (Free & Simple)
Render is a popular platform for hosting Python apps.

1.  Create a [Render](https://render.com) account.
2.  Connect your GitHub repository.
3.  Select **"Web Service"**.
4.  Render will automatically detect the `Procfile` and use `gunicorn` for the web server.
5.  **Important**: Set a `SECRET_KEY` environment variable in the Render dashboard.

---

## ☁️ Option 3: Heroku
1.  Initialize a Git repo: `git init`.
2.  Commit your code: `git add . && git commit -m "Deployment ready"`.
3.  Create an app: `heroku create`.
4.  Deploy: `git push heroku main`.

---

## 🔑 Environment Variables
For production, it is recommended to set these variables in your hosting provider's dashboard:
- `SECRET_KEY`: A random secure string for sessions.
- `TF_ENABLE_ONEDNN_OPTS`: 0 (Recommended for stability).
- `PORT`: 8080 (Matches the configuration).

## 📂 Multi-User Persistence
The `users.json` file stores account data. If you deploy using a container or on a platform with "ephemeral storage" (like Heroku), accounts will be lost when the server restarts.
- **Solution**: For a professional "any site" production app, you should eventually migrate `users.json` to a database like **PostgreSQL** or **MongoDB**.
