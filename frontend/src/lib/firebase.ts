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

function makeGoogleProvider(): GoogleAuthProvider {
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: "select_account" });
  return provider;
}

export async function signInWithGoogleIdToken(): Promise<string | null> {
  const auth = getFirebaseAuth();
  const provider = makeGoogleProvider();

  // Some browsers/extensions override or disable window.open, causing signInWithPopup
  // to throw "window.open is not a function". Fall back cleanly to redirect flow.
  const canPopup = typeof window !== "undefined" && typeof window.open === "function";
  if (!canPopup) {
    await signInWithRedirect(auth, provider);
    return null;
  }

  try {
    const cred = await signInWithPopup(auth, provider);
    return cred.user.getIdToken();
  } catch (err) {
    const msg = err instanceof Error ? err.message.toLowerCase() : "";
    const code = (err as { code?: string })?.code || "";
    if (
      msg.includes("window.open") ||
      code === "auth/popup-blocked" ||
      code === "auth/operation-not-supported-in-this-environment"
    ) {
      await signInWithRedirect(auth, provider);
      return null;
    }
    throw err;
  }
}

export async function consumeGoogleRedirectIdToken(): Promise<string | null> {
  if (!isFirebaseConfigured) return null;
  const auth = getFirebaseAuth();
  const cred = await getRedirectResult(auth);
  if (!cred) return null;
  return cred.user.getIdToken();
}
