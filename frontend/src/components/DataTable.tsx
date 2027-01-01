"use client";

import { useMemo } from "react";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from "@tanstack/react-table";

export default function DataTable({ rows, maxHeight = "max-h-72" }: { rows: Record<string, unknown>[]; maxHeight?: string }) {
  const columns = useMemo<ColumnDef<Record<string, unknown>>[]>(() => {
    if (!rows.length) return [];
    return Object.keys(rows[0]).map((key) => ({
      accessorKey: key,
      header: key,
      cell: (info) => {
        const val = info.getValue();
        if (val === null || val === undefined) return <span className="italic text-zinc-400">null</span>;
        return String(val);
      },
    }));
  }, [rows]);

  const table = useReactTable({ data: rows, columns, getCoreRowModel: getCoreRowModel() });

  if (!rows.length) return null;

  return (
    <div className={`mt-3 overflow-auto rounded-xl border border-neutral-200 bg-white ${maxHeight}`}>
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
  );
}
