/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    const rules = [];
    const projectId = process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID;
    if (projectId) {
      rules.push({
        source: "/__/auth/:path*",
        destination: `https://${projectId}.firebaseapp.com/__/auth/:path*`,
      });
    }
    const backendBase = (
      process.env.NEXT_PUBLIC_API_BASE ||
      "https://emma-backend-pcr0.onrender.com/api"
    ).replace(/\/$/, "");
    rules.push({
      source: "/api/:path*",
      destination: `${backendBase}/:path*`,
    });
    return rules;
  },
};

module.exports = nextConfig;
