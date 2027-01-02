import { getApps, initializeApp, type FirebaseApp } from "firebase/app";
import {
  GoogleAuthProvider,
  browserLocalPersistence,
  getAuth,
  getRedirectResult,
  setPersistence,
  signInWithPopup,
  signInWithRedirect,
  type Auth,
} from "firebase/auth";

const rawAuthDomain = process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN || "";
const projectId = process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID || "";

function resolveAuthDomain(): string {
  // Use the current origin as authDomain in production so Firebase redirect auth runs
  // first-party through next.config.js's /__/auth/:path* rewrite (prevents Chrome/Brave
  // third-party storage partitioning from silently dropping getRedirectResult()).
  if (
    typeof window !== "undefined" &&
    window.location.protocol === "https:" &&
    window.location.hostname !== "localhost" &&
    window.location.hostname !== "127.0.0.1"
  ) {
    return window.location.host;
  }
  return rawAuthDomain;
}

export const isFirebaseConfigured = Boolean(
  process.env.NEXT_PUBLIC_FIREBASE_API_KEY &&
    (rawAuthDomain || typeof window !== "undefined") &&
    projectId &&
    process.env.NEXT_PUBLIC_FIREBASE_APP_ID
);

let cachedApp: FirebaseApp | null = null;
let cachedAuth: Auth | null = null;
let redirectPromise: Promise<GoogleAuthResult | null> | null = null;

function getFirebaseAuth(): Auth {
  if (!isFirebaseConfigured) {
    throw new Error("Google sign-in is not configured yet. Add NEXT_PUBLIC_FIREBASE_* variables in Vercel.");
  }
  if (!cachedApp) {
    cachedApp = getApps().length
      ? getApps()[0]
      : initializeApp({
          apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY || "",
          authDomain: resolveAuthDomain(),
          projectId,
          appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID || "",
        });
  }
  if (!cachedAuth) {
    cachedAuth = getAuth(cachedApp);
    // Ensure auth state survives redirects reliably
    setPersistence(cachedAuth, browserLocalPersistence).catch(() => {});
  }
  return cachedAuth;
}

export type GoogleAuthMode = "login" | "signup";

export interface GoogleAuthResult {
  idToken: string;
  displayName: string | null;
  mode: GoogleAuthMode;
}

const MODE_STORAGE_KEY = "emma_google_auth_mode";

function makeGoogleProvider(): GoogleAuthProvider {
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: "select_account" });
  return provider;
}

function savePendingMode(mode: GoogleAuthMode): void {
  try {
    sessionStorage.setItem(MODE_STORAGE_KEY, JSON.stringify({ mode, ts: Date.now() }));
  } catch {
    // ignore storage errors
  }
}

function peekPendingMode(): GoogleAuthMode | null {
  try {
    const raw = sessionStorage.getItem(MODE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { mode?: string; ts?: number };
    if (typeof parsed.ts === "number" && Date.now() - parsed.ts > 3 * 60 * 1000) {
      sessionStorage.removeItem(MODE_STORAGE_KEY);
      return null;
    }
    if (parsed.mode === "signup" || parsed.mode === "login") return parsed.mode;
    return null;
  } catch {
    return null;
  }
}

function clearPendingMode(): void {
  try {
    sessionStorage.removeItem(MODE_STORAGE_KEY);
    localStorage.removeItem(MODE_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

export async function signInWithGoogleIdToken(mode: GoogleAuthMode): Promise<GoogleAuthResult | null> {
  const auth = getFirebaseAuth();
  const provider = makeGoogleProvider();

  // Some browsers/extensions override or disable window.open, causing signInWithPopup
  // to throw "window.open is not a function". Fall back cleanly to first-party redirect flow.
  const canPopup = typeof window !== "undefined" && typeof window.open === "function";
  if (!canPopup) {
    savePendingMode(mode);
    await signInWithRedirect(auth, provider);
    return null;
  }

  try {
    const cred = await signInWithPopup(auth, provider);
    const idToken = await cred.user.getIdToken();
    clearPendingMode();
    return {
      idToken,
      displayName: cred.user.displayName || null,
      mode,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message.toLowerCase() : "";
    const code = (err as { code?: string })?.code || "";
    if (
      msg.includes("window.open") ||
      code === "auth/popup-blocked" ||
      code === "auth/operation-not-supported-in-this-environment"
    ) {
      savePendingMode(mode);
      await signInWithRedirect(auth, provider);
      return null;
    }
    throw err;
  }
}

export function hasPendingGoogleRedirect(): GoogleAuthMode | null {
  return peekPendingMode();
}

export function consumeGoogleRedirectIdToken(): Promise<GoogleAuthResult | null> {
  // Singleton guard prevents React StrictMode double-mounts from consuming the redirect twice.
  if (redirectPromise) return redirectPromise;

  redirectPromise = (async () => {
    if (!isFirebaseConfigured) return null;
    const pendingMode = peekPendingMode();
    const auth = getFirebaseAuth();
    try {
      const cred = await getRedirectResult(auth);
      if (cred?.user) {
        const idToken = await cred.user.getIdToken();
        const mode = pendingMode || "login";
        clearPendingMode();
        return {
          idToken,
          displayName: cred.user.displayName || null,
          mode,
        };
      }

      // If we know a redirect was just started, check auth.currentUser as fallback
      // before surfacing an explicit error instead of silently looping back to login.
      if (pendingMode) {
        await auth.authStateReady();
        if (auth.currentUser) {
          const idToken = await auth.currentUser.getIdToken();
          clearPendingMode();
          return {
            idToken,
            displayName: auth.currentUser.displayName || null,
            mode: pendingMode,
          };
        }
        clearPendingMode();
        throw new Error(
          "Google redirect completed without returning a session. Please allow popups or third-party cookies for this site, or sign up with email and password."
        );
      }
      return null;
    } catch (err) {
      clearPendingMode();
      throw err;
    }
  })();

  return redirectPromise;
}
