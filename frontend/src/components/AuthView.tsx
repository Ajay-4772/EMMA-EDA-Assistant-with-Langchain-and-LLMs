"use client";

import { useEffect, useLayoutEffect, useState } from "react";
import { Check, Eye, EyeOff } from "lucide-react";
import { api } from "@/lib/api";
import EmmaLogo from "@/components/EmmaLogo";
import ThemeToggle from "@/components/ThemeToggle";
import {
  consumeGoogleRedirectIdToken,
  hasPendingGoogleRedirect,
  isFirebaseConfigured,
  signInWithGoogleIdToken,
  type GoogleAuthMode,
} from "@/lib/firebase";
import type { User } from "@/types";

const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

function GoogleIcon() {
  return (
    <svg className="h-4 w-4" viewBox="0 0 24 24" aria-hidden="true">
      <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" />
      <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" />
      <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" />
      <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" />
    </svg>
  );
}

export default function AuthView({ onAuthenticated }: { onAuthenticated: (user: User) => void }) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [message, setMessage] = useState("");
  const [isError, setIsError] = useState(false);
  const [shakeKey, setShakeKey] = useState(0);
  const [status, setStatus] = useState<"idle" | "loading" | "success">("idle");
  const [pendingGoogleMode, setPendingGoogleMode] = useState<GoogleAuthMode | null>(null);

  const emailInvalid = email.length > 0 && !EMAIL_RE.test(email.trim());
  const pwTooShort = mode === "signup" && password.length > 0 && password.length < 8;
  const pwMismatch = mode === "signup" && confirmPassword.length > 0 && password !== confirmPassword;
  const pwStrength =
    password.length === 0
      ? 0
      : password.length < 8
        ? 1
        : /[A-Z]/.test(password) && /\d/.test(password) && /[^A-Za-z0-9]/.test(password)
          ? 3
          : 2;

  function triggerError(text: string) {
    setIsError(true);
    setMessage(text);
    setShakeKey((k) => k + 1);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setMessage("");
    setIsError(false);

    if (!EMAIL_RE.test(email.trim())) {
      triggerError("Please enter a valid email address.");
      return;
    }
    if (mode === "signup") {
      if (password.length < 8) {
        triggerError("Password must be at least 8 characters long.");
        return;
      }
      if (password !== confirmPassword) {
        triggerError("Passwords do not match.");
        return;
      }
    }

    setStatus("loading");
    try {
      const user =
        mode === "signup"
          ? await api.signup(name, email.trim(), password)
          : await api.login(email.trim(), password);
      setStatus("success");
      setTimeout(() => onAuthenticated(user), 650);
    } catch (err) {
      setStatus("idle");
      triggerError(err instanceof Error ? err.message : "Authentication failed.");
    }
  }

  useLayoutEffect(() => {
    const pending = hasPendingGoogleRedirect();
    if (pending) {
      setPendingGoogleMode(pending);
      setMode(pending);
      setStatus("loading");
    }
  }, []);

  useEffect(() => {
    let active = true;
    consumeGoogleRedirectIdToken()
      .then(async (result) => {
        if (!active) return;
        if (!result) {
          setPendingGoogleMode(null);
          return;
        }
        setPendingGoogleMode(result.mode);
        setMode(result.mode);
        setStatus("loading");
        const user = await api.firebaseLogin(result.idToken, result.mode, result.displayName);
        if (!active) return;
        setStatus("success");
        setTimeout(() => onAuthenticated(user), 400);
      })
      .catch((err) => {
        if (!active) return;
        setPendingGoogleMode(null);
        setStatus("idle");
        triggerError(err instanceof Error ? err.message : "Google sign-in failed.");
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleGoogleSignIn() {
    setMessage("");
    setIsError(false);
    if (!isFirebaseConfigured) {
      triggerError("Google sign-in is not configured yet. Please use email and password.");
      return;
    }
    setStatus("loading");
    try {
      const result = await signInWithGoogleIdToken(mode);
      if (!result) {
        // Redirect flow started; browser will navigate to Google.
        return;
      }
      const user = await api.firebaseLogin(result.idToken, result.mode, result.displayName);
      setStatus("success");
      setTimeout(() => onAuthenticated(user), 650);
    } catch (err) {
      setStatus("idle");
      triggerError(err instanceof Error ? err.message : "Google sign-in failed.");
    }
  }

  function switchMode(next: "login" | "signup") {
    setMode(next);
    setMessage("");
    setIsError(false);
    setConfirmPassword("");
    setStatus("idle");
  }

  const buttonLabel =
    status === "loading"
      ? mode === "signup"
        ? "Creating account..."
        : "Signing in..."
      : status === "success"
        ? mode === "signup"
          ? "Account created"
          : "Signed in"
        : mode === "login"
          ? "Login"
          : "Sign up";

  if (pendingGoogleMode) {
    const label =
      status === "success"
        ? pendingGoogleMode === "signup"
          ? "Account created"
          : "Signed in"
        : pendingGoogleMode === "signup"
          ? "Creating your account..."
          : "Signing you in...";
    return (
      <main className="flex min-h-screen items-center justify-center bg-white px-4 py-6">
        <div className="animate-fade-in flex flex-col items-center gap-4 text-center">
          <EmmaLogo size={40} />
          <div className="flex items-center gap-1.5">
            {status === "success" ? (
              <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-black text-white">
                <Check className="h-3 w-3" />
              </span>
            ) : (
              <>
                <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "0ms" }} />
                <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "160ms" }} />
                <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "320ms" }} />
              </>
            )}
          </div>
          <p className="text-sm font-medium text-black">{label}</p>
        </div>
      </main>
    );
  }

  return (
    <main className="relative flex min-h-screen items-center justify-center bg-white px-4 py-6">
      <div className="fixed right-4 top-4 z-40">
        <ThemeToggle variant="icon" />
      </div>
      <section
        key={shakeKey}
        className={`w-full max-w-[348px] rounded-2xl border border-neutral-200 bg-white p-6 shadow-[0_8px_30px_rgba(0,0,0,0.05)] ${
          shakeKey > 0 ? "animate-shake" : "animate-fade-up"
        }`}
      >
        <div className="mb-4 flex items-center justify-center gap-2.5">
          <EmmaLogo size={30} />
          <span className="text-sm font-semibold tracking-tight text-black">EMMA</span>
        </div>

        <div className="mb-4 text-center">
          <h1 className="text-lg font-semibold tracking-tight text-black">
            {mode === "login" ? "Login to your account" : "Create your account"}
          </h1>
          <p className="mt-1 text-xs text-neutral-500">
            {mode === "login" ? "Enter your email and password to login" : "Enter your details to get started"}
          </p>
        </div>

        <button
          type="button"
          disabled={status !== "idle"}
          onClick={handleGoogleSignIn}
          className="press flex w-full items-center justify-center gap-2 rounded-lg border border-neutral-200 bg-white py-2 text-xs font-medium text-neutral-800 hover:bg-neutral-50 disabled:opacity-40"
        >
          <GoogleIcon />
          <span>{mode === "signup" ? "Sign up with Google" : "Continue with Google"}</span>
        </button>

        <div className="my-3.5 flex items-center gap-2.5 text-[11px] text-neutral-400">
          <span className="h-px flex-1 bg-neutral-200" />
          <span>Or continue with email</span>
          <span className="h-px flex-1 bg-neutral-200" />
        </div>

        <form onSubmit={handleSubmit} noValidate className="space-y-3">
          {mode === "signup" && (
            <div className="space-y-1">
              <label htmlFor="auth-name" className="block text-xs font-medium text-black">
                Name
              </label>
              <input
                id="auth-name"
                name="name"
                type="text"
                autoComplete="name"
                placeholder="Your name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-lg border border-neutral-200 bg-white px-3 py-1.5 text-xs text-black outline-none transition placeholder:text-neutral-400 focus:border-black"
              />
            </div>
          )}

          <div className="space-y-1">
            <label htmlFor="auth-email" className="block text-xs font-medium text-black">
              Email
            </label>
            <input
              id="auth-email"
              name="email"
              type="email"
              autoComplete="email"
              placeholder="you@company.com"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className={`w-full rounded-lg border bg-white px-3 py-1.5 text-xs text-black outline-none transition placeholder:text-neutral-400 ${
                emailInvalid ? "border-red-500 focus:border-red-600" : "border-neutral-200 focus:border-black"
              }`}
            />
            {emailInvalid && <p className="text-[10px] text-red-600">Enter a valid email address.</p>}
          </div>

          <div className="space-y-1">
            <label htmlFor="auth-password" className="block text-xs font-medium text-black">
              Password
            </label>
            <div className="relative">
              <input
                id="auth-password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete={mode === "signup" ? "new-password" : "current-password"}
                placeholder={mode === "signup" ? "Min 8 characters" : "Password"}
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className={`w-full rounded-lg border bg-white px-3 py-1.5 pr-9 text-xs text-black outline-none transition placeholder:text-neutral-400 ${
                  pwTooShort ? "border-red-500 focus:border-red-600" : "border-neutral-200 focus:border-black"
                }`}
              />
              <button
                type="button"
                onClick={() => setShowPassword((v) => !v)}
                className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-neutral-400 transition hover:text-black"
                aria-label={showPassword ? "Hide password" : "Show password"}
              >
                {showPassword ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </button>
            </div>
            {mode === "signup" && password.length > 0 && (
              <div className="flex items-center gap-1 pt-0.5">
                {[1, 2, 3].map((step) => (
                  <div
                    key={step}
                    className={`h-1 flex-1 rounded-full transition-colors ${
                      pwStrength >= step
                        ? pwStrength === 1
                          ? "bg-red-500"
                          : pwStrength === 2
                            ? "bg-amber-500"
                            : "bg-emerald-600"
                        : "bg-neutral-200"
                    }`}
                  />
                ))}
                <span className="pl-1 text-[10px] text-neutral-500">
                  {pwStrength === 1 ? "Too short" : pwStrength === 2 ? "Good" : "Strong"}
                </span>
              </div>
            )}
          </div>

          {mode === "signup" && (
            <div className="space-y-1">
              <label htmlFor="auth-confirm" className="block text-xs font-medium text-black">
                Re-enter password
              </label>
              <div className="relative">
                <input
                  id="auth-confirm"
                  name="confirmPassword"
                  type={showConfirm ? "text" : "password"}
                  autoComplete="new-password"
                  placeholder="Confirm password"
                  required
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  className={`w-full rounded-lg border bg-white px-3 py-1.5 pr-9 text-xs text-black outline-none transition placeholder:text-neutral-400 ${
                    pwMismatch ? "border-red-500 focus:border-red-600" : "border-neutral-200 focus:border-black"
                  }`}
                />
                <button
                  type="button"
                  onClick={() => setShowConfirm((v) => !v)}
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-neutral-400 transition hover:text-black"
                  aria-label={showConfirm ? "Hide confirm password" : "Show confirm password"}
                >
                  {showConfirm ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                </button>
              </div>
              {pwMismatch && <p className="text-[10px] text-red-600">Passwords do not match.</p>}
            </div>
          )}

          {mode === "login" && (
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => {
                  setIsError(false);
                  setMessage("Contact your workspace admin or reset via Firebase to recover your password.");
                }}
                className="text-[11px] font-medium text-black underline underline-offset-4 hover:opacity-70"
              >
                Forgot password?
              </button>
            </div>
          )}

          {message && (
            <p
              className={`animate-fade-in rounded-lg border px-2.5 py-1.5 text-[11px] ${
                isError
                  ? "border-red-200 bg-red-50 text-red-700"
                  : "border-neutral-200 bg-neutral-50 text-neutral-700"
              }`}
            >
              {message}
            </p>
          )}

          <button
            type="submit"
            disabled={status !== "idle"}
            className={`press flex w-full items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-medium text-white transition-colors ${
              status === "success" ? "bg-emerald-600" : "bg-black hover:bg-neutral-800"
            } disabled:opacity-75`}
          >
            {status === "success" && <Check className="h-3.5 w-3.5" />}
            <span>{buttonLabel}</span>
          </button>
        </form>

        <p className="mt-4 text-center text-xs text-neutral-500">
          {mode === "login" ? (
            <>
              Don&apos;t have an account?{" "}
              <button
                type="button"
                onClick={() => switchMode("signup")}
                className="font-medium text-black underline underline-offset-4 hover:opacity-70"
              >
                Sign up for free
              </button>
            </>
          ) : (
            <>
              Already have an account?{" "}
              <button
                type="button"
                onClick={() => switchMode("login")}
                className="font-medium text-black underline underline-offset-4 hover:opacity-70"
              >
                Login
              </button>
            </>
          )}
        </p>
      </section>
    </main>
  );
}
