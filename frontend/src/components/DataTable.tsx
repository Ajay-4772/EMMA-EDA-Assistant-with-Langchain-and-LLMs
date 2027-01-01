"use client";

import { useMemo } from "react";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from "@tanstack/react-table";
import { Download } from "lucide-react";

function downloadCsv(rows: Record<string, unknown>[], filename = "emma_results.csv") {
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const escape = (val: unknown) => {
    const str = val === null || val === undefined ? "" : String(val);
    return /[",\n\r]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
  };
  const csv = [cols.map(escape).join(","), ...rows.map((r) => cols.map((c) => escape(r[c])).join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function DataTable({
  rows,
  maxHeight = "max-h-72",
  exportName = "emma_results.csv",
}: {
  rows: Record<string, unknown>[];
  maxHeight?: string;
  exportName?: string;
}) {
  const columns = useMemo<ColumnDef<Record<string, unknown>>[]>(() => {
    if (!rows.length) return [];
    return Object.keys(rows[0]).map((key) => ({
      accessorKey: key,
      header: key,
      cell: (info) => {
        const val = info.getValue();
        if (val === null || val === undefined) return <span className="italic text-neutral-400">null</span>;
        return String(val);
      },
    }));
  }, [rows]);

  const table = useReactTable({ data: rows, columns, getCoreRowModel: getCoreRowModel() });

  if (!rows.length) return null;

  return (
    <div className="mt-3 overflow-hidden rounded-xl border border-neutral-200 bg-white">
      <div className="flex items-center justify-between border-b border-neutral-100 bg-neutral-50/60 px-3 py-1.5 text-[11px] text-neutral-500">
        <span>{rows.length.toLocaleString()} row{rows.length === 1 ? "" : "s"}</span>
        <button
          type="button"
          onClick={() => downloadCsv(rows, exportName)}
          className="inline-flex items-center gap-1 font-medium text-neutral-700 transition hover:text-black"
        >
          <Download className="h-3 w-3" /> CSV
        </button>
      </div>
      <div className={`overflow-auto ${maxHeight}`}>
        <table className="min-w-full divide-y divide-neutral-200 text-xs">
          <thead className="sticky top-0 bg-neutral-50">
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((header) => (
                  <th key={header.id} className="whitespace-nowrap px-3.5 py-2 text-left font-medium text-neutral-600">
                    {flexRender(header.column.columnDef.header, header.getContext())}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody className="divide-y divide-neutral-100">
            {table.getRowModel().rows.map((row) => (
              <tr key={row.id} className="hover:bg-neutral-50">
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id} className="whitespace-nowrap px-3.5 py-2 text-neutral-800">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
