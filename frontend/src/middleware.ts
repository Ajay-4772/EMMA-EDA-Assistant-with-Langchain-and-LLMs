import { NextResponse, type NextRequest } from "next/server";

export function middleware(request: NextRequest) {
  const host = (request.headers.get("host") || "").toLowerCase();
  const pathname = request.nextUrl.pathname;

  // Match admin.* or emma-admin* hostnames (e.g. emma-admin-8838.vercel.app)
  const isAdminHost = host.startsWith("admin.") || host.startsWith("emma-admin");
  if (isAdminHost && pathname === "/") {
    const url = request.nextUrl.clone();
    url.pathname = "/admin";
    return NextResponse.rewrite(url);
  }

  // Optional lock: hide /admin on the main public app domain
  const hideAdminOnMain = process.env.NEXT_PUBLIC_HIDE_ADMIN_ON_MAIN === "true";
  if (hideAdminOnMain && !isAdminHost && pathname.startsWith("/admin")) {
    return new NextResponse("Not Found", { status: 404 });
  }

  return NextResponse.next();
}

export const config = {
  matcher: ["/", "/admin/:path*"],
};
