import { getApps, initializeApp, type FirebaseApp } from "firebase/app";
import {
  GoogleAuthProvider,
  getAuth,
  getRedirectResult,
  signInWithPopup,
  signInWithRedirect,
  type Auth,
} from "firebase/auth";

const firebaseConfig = {
  apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY || "",
  authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN || "",
  projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID || "",
  appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID || "",
};

export const isFirebaseConfigured = Boolean(
  firebaseConfig.apiKey && firebaseConfig.authDomain && firebaseConfig.projectId && firebaseConfig.appId
);

let cachedApp: FirebaseApp | null = null;
let cachedAuth: Auth | null = null;

function getFirebaseAuth(): Auth {
  if (!isFirebaseConfigured) {
    throw new Error("Google sign-in is not configured yet. Add NEXT_PUBLIC_FIREBASE_* variables in Vercel.");
  }
  if (!cachedApp) {
    cachedApp = getApps().length ? getApps()[0] : initializeApp(firebaseConfig);
  }
  if (!cachedAuth) {
    cachedAuth = getAuth(cachedApp);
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
    sessionStorage.setItem(MODE_STORAGE_KEY, mode);
  } catch {
    // ignore storage errors
  }
}

function readPendingMode(): GoogleAuthMode {
  try {
    const val = sessionStorage.getItem(MODE_STORAGE_KEY);
    sessionStorage.removeItem(MODE_STORAGE_KEY);
    return val === "signup" ? "signup" : "login";
  } catch {
    return "login";
  }
}

export async function signInWithGoogleIdToken(mode: GoogleAuthMode): Promise<GoogleAuthResult | null> {
  const auth = getFirebaseAuth();
  const provider = makeGoogleProvider();

  // Some browsers/extensions override or disable window.open, causing signInWithPopup
  // to throw "window.open is not a function". Fall back cleanly to redirect flow.
  const canPopup = typeof window !== "undefined" && typeof window.open === "function";
  if (!canPopup) {
    savePendingMode(mode);
    await signInWithRedirect(auth, provider);
    return null;
  }

  try {
    const cred = await signInWithPopup(auth, provider);
    const idToken = await cred.user.getIdToken();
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

export async function consumeGoogleRedirectIdToken(): Promise<GoogleAuthResult | null> {
  if (!isFirebaseConfigured) return null;
  const auth = getFirebaseAuth();
  const cred = await getRedirectResult(auth);
  if (!cred) return null;
  const idToken = await cred.user.getIdToken();
  return {
    idToken,
    displayName: cred.user.displayName || null,
    mode: readPendingMode(),
  };
}
